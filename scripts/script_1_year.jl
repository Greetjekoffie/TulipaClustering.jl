using Pkg
Pkg.activate(".")
Pkg.add(["TulipaEnergyModel", "TulipaIO", "DuckDB", "DataFrames", "Plots", "Distances", "Gurobi"])
Pkg.build("Gurobi")
Pkg.instantiate()

push!(LOAD_PATH, joinpath(pwd(), "src"))

using Revise
import TulipaIO as TIO
import TulipaEnergyModel as TEM
import TulipaClustering as TC
using DuckDB
using DataFrames
using Plots
using Distances
using Random
using Gurobi
using Statistics
using Clustering
using PrettyTables
using JuMP


function get_total_investment_cost( benchmark_connection, expressions)
    opt_assets = [JuMP.value(x) for x in expressions[:available_asset_units_simple_method].expressions[:assets]]
    opt_storage = [JuMP.value(x) for x in expressions[:available_energy_units_simple_method].expressions[:energy]]

    # 2. Query Asset CAPEX Multipliers and compute cost
    idx_assets = DuckDB.query(benchmark_connection,
        "SELECT var.id, obj.weight_for_asset_investment_discount * obj.investment_cost * obj.capacity AS cost
        FROM var_assets_investment AS var
        LEFT JOIN t_objective_assets as obj ON var.asset = obj.asset AND var.milestone_year = obj.milestone_year
        ORDER BY var.id"
    )
    assets_capex = sum(row.cost * val for (row, val) in zip(idx_assets, opt_assets))

    # 3. Query Storage CAPEX Multipliers and compute cost
    idx_storage = DuckDB.query(benchmark_connection,
        "SELECT var.id, obj.weight_for_asset_investment_discount * obj.investment_cost_storage_energy * obj.capacity_storage_energy AS cost
        FROM var_assets_investment_energy AS var
        LEFT JOIN t_objective_assets as obj ON var.asset = obj.asset AND var.milestone_year = obj.milestone_year
        ORDER BY var.id"
    )
    storage_capex = nrow(DataFrame(idx_storage)) > 0 ? sum(row.cost * val for (row, val) in zip(idx_storage, opt_storage)) : 0.0

    # 4. Check if flows exist (your printout shows 0 rows for :available_flow_units_simple_method)
    flows_capex = 0.0
    idx_flows = DuckDB.query(benchmark_connection,
        "SELECT var.id, obj.weight_for_flow_investment_discount * obj.investment_cost * obj.capacity AS cost
        FROM var_flows_investment AS var
        LEFT JOIN t_objective_flows as obj ON var.from_asset = obj.from_asset AND var.to_asset = obj.to_asset AND var.milestone_year = obj.milestone_year
        ORDER BY var.id"
    )
    if !isempty(idx_flows)
        opt_flows = [JuMP.value(x) for x in expressions[:available_flow_units_simple_method].expressions[:export]]
        flows_capex = sum(row.cost * val for (row, val) in zip(idx_flows, opt_flows))
    end

    # 5. Compute total CAPEX
    optimal_total_capex = assets_capex + storage_capex + flows_capex
end

function fix_variables_from_solution!(benchmark_model, reduced_model, var_symbol)

    var_to_fix = benchmark_model.variables[var_symbol].container
    val_to_fix = JuMP.value(reduced_model.variables[var_symbol].container)

    for (var, val) in zip(var_to_fix, val_to_fix)
        JuMP.fix(var, val; force=true)
    end
end


function run_benchmarking_experiment(connection, steps, method_symbol, method_label, energy_problem_benchmark, C_full, period_duration, OPTIMIZER)
    regrets = Float64[]
    times = Float64[]
    loss_of_loads = Vector{Float64}[]
    sses = Float64[]
    silhouette_scores = Float64[]
    investment_costs = Float64[]

    for i in eachindex(steps)
        clusters_cnt = steps[i]
        start_time = time_ns()

        TC.cluster!(connection, period_duration, clusters_cnt; method = method_symbol)

        elapsed_time = time_ns() - start_time

        tables_to_fix = ["profiles_rep_periods", "rep_periods_data", "rep_periods_mapping", "timeframe_data"]
        for table in tables_to_fix
            try
                DBInterface.execute(connection, "ALTER TABLE $table RENAME COLUMN year TO milestone_year")
            catch
                # Column might already be renamed
            end
            DBInterface.execute(connection, "UPDATE $table SET milestone_year = 2030 WHERE milestone_year IS NULL")
        end

        TEM.populate_with_defaults!(connection)
        optimizer_params = Dict{String, Any}("OutputFlag" => 0, "LogToConsole" => 0)
        energy_problem = TEM.run_scenario(connection; optimizer = OPTIMIZER, optimizer_parameters = optimizer_params, show_log = false)

        fix_variables_from_solution!(energy_problem_benchmark, energy_problem, :assets_investment)
        fix_variables_from_solution!(energy_problem_benchmark, energy_problem, :assets_investment_energy)

        expressions = energy_problem.expressions
        push!(investment_costs, get_total_investment_cost(connection, expressions))

        JuMP.optimize!(energy_problem_benchmark.model)
        C_agg_path = JuMP.objective_value(energy_problem_benchmark.model)
        regret = ((C_agg_path - C_full) / C_full) * 100
        push!(regrets, regret)

        lol = (DBInterface.execute(connection, "SELECT * FROM var_flow WHERE from_asset LIKE 'ens' AND solution > 0;") |> DataFrame).solution
        push!(loss_of_loads, lol)

        rep_periods_mapping = TIO.get_table(connection, "rep_periods_mapping")
        assignment_map = Dict(row.period => row.rep_period for row in eachrow(rep_periods_mapping))

        profiles_long = DBInterface.execute(connection, "SELECT * FROM profiles") |> DataFrame
        profiles_long.period = ceil.(Int, profiles_long.timestep ./ 24)

        orig_map = Dict(g.period[1] => g.value for g in groupby(profiles_long, :period))
        rep_data_long = DBInterface.execute(connection, "SELECT * FROM profiles_rep_periods") |> DataFrame
        rep_data_map = Dict(g.rep_period[1] => g.value for g in groupby(rep_data_long, :rep_period))

        sse_val = 0.0
        for row in eachrow(rep_periods_mapping)
            v_orig = orig_map[row.period]
            v_rep  = rep_data_map[row.rep_period]
            sse_val += Distances.evaluate(SqEuclidean(), v_orig, v_rep)
        end
        push!(sses, sse_val)

        if i == 1
            push!(silhouette_scores, 0.0)
        else
            assignments_final = Int.([assignment_map[p] for p in 1:365])
            data_matrix = hcat([orig_map[p] for p in 1:365]...)
            D_final = pairwise(SqEuclidean(), data_matrix, dims=2)
            avg_sil = mean(silhouettes(assignments_final, D_final))
            push!(silhouette_scores, avg_sil)
        end

        for var_symbol in [:assets_investment, :assets_investment_energy]
            for var in energy_problem_benchmark.variables[var_symbol].container
                if JuMP.is_fixed(var)
                    JuMP.unfix(var)
                end
            end
        end

        push!(times, elapsed_time)
        println("Clusters: $clusters_cnt | Regret: $regret% | Method: $method_label")
    end

    return (regrets=regrets, times=times, sses=sses, silhouettes=silhouette_scores, lols=loss_of_loads, investment_costs=investment_costs)
end

const GRB_ENV = Gurobi.Env()
const OPTIMIZER = () -> Gurobi.Optimizer(GRB_ENV)

connection = DBInterface.connect(DuckDB.DB)
benchmark_connection = DBInterface.connect(DuckDB.DB)
input_dir = "my-awesome-energy-system/tutorial-4"

TIO.read_csv_folder(connection, input_dir)
profiles_wide_df = TIO.get_table(connection, "profiles_wide")

TC.transform_wide_to_long!(
    connection,
    "profiles_wide",
    "profiles";
)

TIO.read_csv_folder(benchmark_connection, input_dir)
profiles_wide_df = TIO.get_table(benchmark_connection, "profiles_wide")

TC.transform_wide_to_long!(
    benchmark_connection,
    "profiles_wide",
    "profiles";
)

period_duration = 24

clusters = TC.cluster!(benchmark_connection, period_duration, 365; method = :k_means)

tables_to_fix = ["profiles_rep_periods", "rep_periods_data", "rep_periods_mapping", "timeframe_data"]

for table in tables_to_fix
    try
        DBInterface.execute(benchmark_connection, "ALTER TABLE $table RENAME COLUMN year TO milestone_year")
    catch
        @info "Column 'year' not found in $table, attempting to add milestone_year directly."
    end
    DBInterface.execute(benchmark_connection, "UPDATE $table SET milestone_year = 2030 WHERE milestone_year IS NULL")
end

TEM.populate_with_defaults!(benchmark_connection)

optimizer_params = Dict{String, Any}("OutputFlag" => 0, "LogToConsole" => 0)
energy_problem_benchmark = TEM.run_scenario(benchmark_connection; optimizer = OPTIMIZER, optimizer_parameters = optimizer_params, show_log = false)
expressions = energy_problem_benchmark.expressions

C_full = JuMP.objective_value(energy_problem_benchmark.model)
optimal_total_capex = get_total_investment_cost(benchmark_connection, expressions)
optimal_lol = (DBInterface.execute(benchmark_connection, "SELECT * FROM var_flow WHERE from_asset LIKE 'ens' AND solution > 0;") |> DataFrame).solution

steps =   [1,3,5,7,9,11,13,15,17,20,23,27,30,33,37,40,45,55,65,75,88,100,125,150,200,250,300,365] # collect(1:3:365)


methods = [
    # (id=:my_kmeans,    sym=:my_k_means,    label="My K-Means",    color=:red,    style=:solid),
    (id=:my_kmedoids,  sym=:my_k_medoids,  label="My K-Medoids",  color=:green,  style=:dash),
    # (id=:my_hierarchical_ward, sym=:my_hierarchical_ward, label="My Hierarchical Ward", color=:yellow, style=:dash),
    # (id=:k_means,      sym=:k_means,       label="k_means",   color=:blue,   style=:dash),
    # (id=:k_medoids,    sym=:k_medoids,     label="K-Medoids", color=:cyan,   style=:dash),
    # (id=:convex_hull,  sym=:convex_hull,   label="Convex Hull",   color=:purple,   style=:dashdotdot),
]


results_storage = Dict(m.id => (
    regrets=[], times=[], sses=[], silhouettes=[], lols=[], investment_costs=[]
) for m in methods)

n_seeds = 1
for s in 1:n_seeds
    Random.seed!(s)
    for m in methods
        res = run_benchmarking_experiment(connection, steps, m.sym, m.label,
                                          energy_problem_benchmark, C_full, period_duration, OPTIMIZER)

        push!(results_storage[m.id].regrets,     res.regrets)
        push!(results_storage[m.id].times,       res.times)
        push!(results_storage[m.id].sses,        res.sses)
        push!(results_storage[m.id].silhouettes, res.silhouettes)
        push!(results_storage[m.id].lols,        res.lols)
        push!(results_storage[m.id].investment_costs, res.investment_costs)
    end
end

function get_avg(data_list)
    return vec(mean(hcat(data_list...), dims=2))
end

f_settings = (titlefontsize=24, guidefontsize=22, tickfontsize=18, legendfontsize=18, legend=true)

p_regret  = plot(title="Regret vs Clusters", ylabel="Regret (%)", xlabel="Number of Clusters"; f_settings...)
p_time    = plot(title="Time vs Clusters",   ylabel="Time (s)",   xlabel="Number of Clusters"; f_settings...)
p_lol_occ = plot(title="LoL Occurrences",    ylabel="Count",      xlabel="Number of Clusters"; f_settings...)
p_lol_sum = plot(title="Total LoL",          ylabel="Sum",        xlabel="Number of Clusters"; f_settings...)
p_sse     = plot(title="SSE vs Clusters",    ylabel="SSE",        xlabel="Number of Clusters"; f_settings...)
p_sil     = plot(title="Silhouette Score",   ylabel="Score",      xlabel="Number of Clusters"; f_settings...)
p_investment_cost = plot(title="Total Costs", ylabel="Cost (€)", xlabel="Number of Clusters"; f_settings...)
p_legend = plot(axis=false, grid=false, ticks=false, xlab="", ylab="", title=""; legendfontsize=18)

hline!(p_regret, [0.0], label="Optimal Regret", color=:black, linestyle=:dashdot, linewidth=3)
hline!(p_sse, [0.0], label="Optimal SSE", color=:black, linestyle=:dashdot, linewidth=3)
hline!(p_sil, [0.0], label="Optimal Silhouette Score", color=:black, linestyle=:dashdot, linewidth=3)
hline!(p_lol_occ, [length(optimal_lol)], label="Optimal LoL Occurrences", color=:black, linestyle=:dashdot, linewidth=3)
hline!(p_lol_sum, [sum(optimal_lol)], label="Optimal LoL Sum", color=:black, linestyle=:dashdot, linewidth=3)
hline!(p_investment_cost, [optimal_total_capex], label="Optimal Total CAPEX", color=:black, linestyle=:dashdot, linewidth=3)


plot!(p_legend, [NaN], [NaN], label="Optimal Baselines", color=:black, linestyle=:dashdot, linewidth=3)

for m in methods
    res = results_storage[m.id]

    avg_regret = min.(get_avg(res.regrets), 25)
    avg_time   = min.(get_avg(res.times) ./ 1e9, 5)
    avg_sse    = get_avg(res.sses)
    avg_sil    = get_avg(res.silhouettes)
    avg_lol_occ = get_avg([[length(sd) for sd in seed_data] for seed_data in res.lols])
    avg_lol_sum = get_avg([[isempty(sd) ? 0.0 : sum(sd) for sd in seed_data] for seed_data in res.lols])
    avg_investment_cost = get_avg(res.investment_costs)
    plot_args = (label=m.label, color=m.color, linestyle=m.style, linewidth=4)

    plot!(p_regret,  steps, avg_regret;  plot_args...)
    plot!(p_time,    steps, avg_time;    plot_args...)
    plot!(p_sse,     steps, avg_sse;     plot_args...)
    plot!(p_sil,     steps, avg_sil;     plot_args...)
    plot!(p_lol_occ, steps, avg_lol_occ; plot_args...)
    plot!(p_lol_sum, steps, avg_lol_sum; plot_args...)
    plot!(p_investment_cost, steps, avg_investment_cost; plot_args...)
    plot!(p_legend, [NaN], [NaN], label=m.label, color=m.color, linestyle=m.style, linewidth=4)
end

combined_graph = plot(
    p_regret, p_time, p_lol_occ,
    p_lol_sum, p_sse, p_sil,
    p_investment_cost, p_legend,
    layout=(4, 2),
    size=(2000, 2000),
    margin=10Plots.mm
)

display(combined_graph)


