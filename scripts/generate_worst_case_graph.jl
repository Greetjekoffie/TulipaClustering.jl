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

function get_asset_investment_solutions(connection)
    df = DBInterface.execute(connection, "SELECT asset, solution FROM var_assets_investment") |> DataFrame
    sort!(df, :asset)
    return df.asset, df.solution
end

function get_total_investment_cost( benchmark_connection, expressions)
    opt_assets = [JuMP.value(x) for x in expressions[:available_asset_units_simple_method].expressions[:assets]]
    opt_storage = [JuMP.value(x) for x in expressions[:available_energy_units_simple_method].expressions[:energy]]

    idx_assets = DuckDB.query(benchmark_connection,
        "SELECT var.id, obj.weight_for_asset_investment_discount * obj.investment_cost * obj.capacity AS cost
        FROM var_assets_investment AS var
        LEFT JOIN t_objective_assets as obj ON var.asset = obj.asset AND var.milestone_year = obj.milestone_year
        ORDER BY var.id"
    )
    assets_capex = sum(row.cost * val for (row, val) in zip(idx_assets, opt_assets))

    idx_storage = DuckDB.query(benchmark_connection,
        "SELECT var.id, obj.weight_for_asset_investment_discount * obj.investment_cost_storage_energy * obj.capacity_storage_energy AS cost
        FROM var_assets_investment_energy AS var
        LEFT JOIN t_objective_assets as obj ON var.asset = obj.asset AND var.milestone_year = obj.milestone_year
        ORDER BY var.id"
    )
    storage_capex = nrow(DataFrame(idx_storage)) > 0 ? sum(row.cost * val for (row, val) in zip(idx_storage, opt_storage)) : 0.0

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

    optimal_total_capex = assets_capex + storage_capex + flows_capex
end

function fix_variables_from_solution!(benchmark_model, reduced_model, var_symbol)

    var_to_fix = benchmark_model.variables[var_symbol].container
    val_to_fix = JuMP.value(reduced_model.variables[var_symbol].container)

    for (var, val) in zip(var_to_fix, val_to_fix)
        JuMP.fix(var, val; force=true)
    end
end


function run_benchmarking_experiment(connection, steps, method_symbol, method_label, energy_problem_benchmark, C_full, period_duration, OPTIMIZER, layout, seed)
    regrets = Float64[]
    times = Float64[]
    loss_of_loads = Vector{Float64}[]
    sses = Float64[]
    silhouette_scores = Float64[]
    investment_costs = Float64[]
    asset_capacities_history = Vector{Float64}[]

    for i in eachindex(steps)
        clusters_cnt = steps[i]
        start_time = time_ns()

        TC.cluster!(
            connection,
            period_duration,
            clusters_cnt;
            method = method_symbol,
            distance = Distances.CosineDist(),
            weight_type = :convex,
            layout = layout,
            clustering_kwargs = Dict(:seed => seed, :layer_selection => :pareto)
        )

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

        lol_query = """
            SELECT
                f.solution * m.weight AS scaled_solution
            FROM var_flow f
            INNER JOIN rep_periods_mapping m
                ON f.milestone_year = m.milestone_year
                AND f.rep_period = m.rep_period
            WHERE f.from_asset LIKE 'ens'
            AND f.solution > 0;
        """

        lol = (DBInterface.execute(connection, lol_query) |> DataFrame).scaled_solution
        push!(loss_of_loads, lol)

        _, current_capacities = get_asset_investment_solutions(connection)
        push!(asset_capacities_history, current_capacities)

        rep_periods_mapping = TIO.get_table(connection, "rep_periods_mapping")
        assignment_map = Dict(row.period => row.rep_period for row in eachrow(rep_periods_mapping))

        profiles_long = DBInterface.execute(connection, "SELECT * FROM profiles") |> DataFrame
        profiles_long.period = ceil.(Int, profiles_long.timestep ./ 24)

        orig_map = Dict((g.scenario[1], g.period[1]) => g.value for g in groupby(profiles_long, [:scenario, :period]))
        rep_data_long = DBInterface.execute(connection, "SELECT * FROM profiles_rep_periods") |> DataFrame
        rep_data_map = Dict(g.rep_period[1] => g.value for g in groupby(rep_data_long, :rep_period))

        sse_val = 0.0
        for row in eachrow(rep_periods_mapping)
            v_orig = orig_map[(row.scenario, row.period)]

            # Needed becaude for standard k-medoids somehow an extra rep period is added????
            if row.rep_period <= clusters_cnt
                v_rep  = rep_data_map[row.rep_period]

                sse_val += row.weight * Distances.evaluate(SqEuclidean(), v_orig, v_rep)
            end


        end
        push!(sses, sse_val)

        if i == 1
            push!(silhouette_scores, 1.0)
        else
            all_days = 1:365
            assignments_final = Int.([assignment_map[p] for p in all_days])

            data_matrix = hcat([
                vcat([orig_map[(s, p)] for s in [1995, 2008, 2009]]...)
                for p in all_days
            ]...)

            D_final = pairwise(Euclidean(), data_matrix, dims=2)

            avg_sil = mean(silhouettes(assignments_final, D_final))
            push!(silhouette_scores, avg_sil)
        end

        for var_symbol in [:assets_investment, :assets_investment_energy]
            for var in energy_problem_benchmark.variables[var_symbol].container
                JuMP.unfix(var)
            end
        end

        push!(times, elapsed_time)
        println("Clusters: $clusters_cnt | Regret: $regret% | Method: $method_label | LoL: $(sum(lol))  | Seed: $seed")
    end

    return (regrets=regrets, times=times, sses=sses, silhouettes=silhouette_scores, lols=loss_of_loads, investment_costs=investment_costs, asset_capacities=asset_capacities_history)
end

const GRB_ENV = Gurobi.Env()
const OPTIMIZER = () -> Gurobi.Optimizer(GRB_ENV)

connection = DBInterface.connect(DuckDB.DB)
benchmark_connection = DBInterface.connect(DuckDB.DB)
input_dir = "my-awesome-energy-system/tutorial-9"
layout = TC.ProfilesTableLayout(; year = :year, cols_to_groupby = [:year], cols_to_crossby = [:scenario])

TIO.read_csv_folder(connection, input_dir)
profiles_wide_df = TIO.get_table(connection, "profiles_wide")

TC.transform_wide_to_long!(
    connection,
    "profiles_wide",
    "profiles",
    exclude_columns=["scenario", "year", "timestep"];
)

TIO.read_csv_folder(benchmark_connection, input_dir)
profiles_wide_df = TIO.get_table(benchmark_connection, "profiles_wide")

TC.transform_wide_to_long!(
    benchmark_connection,
    "profiles_wide",
    "profiles",
    exclude_columns=["scenario", "year", "timestep"],
)

period_duration = 24

clusters = TC.cluster!(
    benchmark_connection,
    period_duration,
    1095;
    method = :k_means,
    distance = Distances.CosineDist(),
    weight_type = :convex,
    layout = layout,
    clustering_kwargs = Dict(:seed => 1),
)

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

println("Optimal loss of load sum: $(sum(optimal_lol))")

asset_names, benchmark_asset_solutions = get_asset_investment_solutions(benchmark_connection)
function exponential_steps(start_val, end_val, n; exponent=1.0)
    ts  = range(0, 1; length=n) .^ exponent
    raw = exp.(log(start_val) .+ ts .* (log(end_val) - log(start_val)))

    vals = Vector{Int}(undef, n)
    prev = start_val - 1
    for i in 1:n
        vals[i] = max(round(Int, raw[i]), prev + 1)
        prev = vals[i]
    end
    vals[end] = end_val
    return vals
end

steps = exponential_steps(1, 1095, 50)

methods = [
    (id=:my_kmeans,            sym=:my_k_means,            label="WCA-K-Means",                     color=:red,    style=:solid,   marker=:circle),
    (id=:my_kmedoids,          sym=:my_k_medoids,          label="WCA-K-Medoids",                   color=:green,  style=:solid,   marker=:square),
    (id=:my_hierarchical_ward, sym=:my_hierarchical_ward, label="WCA-Hierarchical",                color=:gold, style=:dot,    marker=:star5),
    (id=:k_medoids_wc,         sym=:k_medoids_wc,          label="K-Medoids (With 10% WC Point)", color=:orange, style=:dashdot,    marker=:diamond),
    (id=:k_means,              sym=:k_means,               label="K-Means",                        color=:blue,   style=:dashdotdot,    marker=:hexagon),
    (id=:k_medoids,            sym=:k_medoids,             label="K-Medoids",                      color=:cyan,   style=:dot,    marker=:xcross),
    (id=:convex_hull,          sym=:convex_hull,           label="Convex Hull",                    color=:purple, style=:dashdot, marker=:pentagon),
]

results_storage = Dict(m.id => (
    regrets=[], times=[], sses=[], silhouettes=[], lols=[], investment_costs=[], asset_capacities=[]
) for m in methods)
deterministic_methods = [:my_hierarchical_ward, :convex_hull]

n_seeds = 5
for s in 1:n_seeds
    for m in methods
        if s > 1 && m.id in deterministic_methods
            push!(results_storage[m.id].regrets,          results_storage[m.id].regrets[1])
            push!(results_storage[m.id].times,            results_storage[m.id].times[1])
            push!(results_storage[m.id].sses,             results_storage[m.id].sses[1])
            push!(results_storage[m.id].silhouettes,      results_storage[m.id].silhouettes[1])
            push!(results_storage[m.id].lols,             results_storage[m.id].lols[1])
            push!(results_storage[m.id].investment_costs,  results_storage[m.id].investment_costs[1])
            push!(results_storage[m.id].asset_capacities, results_storage[m.id].asset_capacities[1])
            continue
        end

        Random.seed!(s)
        res = run_benchmarking_experiment(connection, steps, m.sym, m.label,
                                          energy_problem_benchmark, C_full, period_duration, OPTIMIZER, layout, s)

        push!(results_storage[m.id].regrets,     res.regrets)
        push!(results_storage[m.id].times,       res.times)
        push!(results_storage[m.id].sses,        res.sses)
        push!(results_storage[m.id].silhouettes, res.silhouettes)
        push!(results_storage[m.id].lols,        res.lols)
        push!(results_storage[m.id].investment_costs, res.investment_costs)
        push!(results_storage[m.id].asset_capacities, res.asset_capacities)
    end
end

function get_avg(data_list)
    return vec(mean(hcat(data_list...), dims=2))
end

function get_avg_capacities(capacities_by_seed)
    num_steps = length(capacities_by_seed[1])
    num_assets = length(capacities_by_seed[1][1])
    avg_matrix = zeros(num_steps, num_assets)
    for step_idx in 1:num_steps
        for asset_idx in 1:num_assets
            avg_matrix[step_idx, asset_idx] = mean(capacities_by_seed[s][step_idx][asset_idx] for s in 1:length(capacities_by_seed))
        end
    end
    return avg_matrix
end

using Statistics: std

f_settings = (titlefontsize=13, guidefontsize=11, tickfontsize=9,
              legendfontsize=8, legend=false, size=(550, 200), margin=5Plots.mm)

get_min(data) = [minimum(getindex.(data, i)) for i in 1:length(data[1])]
get_max(data) = [maximum(getindex.(data, i)) for i in 1:length(data[1])]

y_limits = Dict(
    :regret  => (0.0, 20.0),
    :time    => (0.0, 30.0),
    :lol_occ => (0.0, length(optimal_lol) * 1.5),
    :lol_sum => (0.0, sum(optimal_lol) * 3.0),
    :sse     => (0.0, 5000.0),
    :sil     => (-0.4, 0.8),
    :costs   => (optimal_total_capex * 0.7, optimal_total_capex * 1.3),
)

comparison_groups = [
    (title = "K-Medoids vs WCA-K-Medoids", ids = [:k_medoids, :my_kmedoids]),
    (title = "K-Means vs WCA-K-Means",     ids = [:k_means, :my_kmeans]),
    (title = "Hierarchical vs Baseline",   ids = [:my_hierarchical_ward, :convex_hull]),
    (title = "Comparison of WCA Methods",  ids = [:my_kmeans, :my_kmedoids, :my_hierarchical_ward, :k_medoids_wc]),
    (title = "WCA Comparison Set",         ids = [:convex_hull, :my_kmeans, :k_medoids_wc]),
]

all_methods = Dict(
    :my_kmeans            => (label="WCA-K-Means",    color=:red,    style=:solid,      marker=:circle),
    :my_kmedoids          => (label="WCA-K-Medoids",   color=:green,  style=:solid,      marker=:square),
    :my_hierarchical_ward => (label="WCA-Hierarchical", color=:gold,   style=:dot,        marker=:star5),
    :k_medoids_wc         => (label="K-Medoids (10% WC)", color=:orange, style=:dashdot,  marker=:diamond),
    :k_means              => (label="K-Means",          color=:blue,   style=:dashdotdot, marker=:hexagon),
    :k_medoids            => (label="K-Medoids",        color=:cyan,   style=:dot,        marker=:xcross),
    :convex_hull          => (label="Convex Hull",      color=:purple, style=:dashdot,    marker=:pentagon),
)

PLOTS_DIR = joinpath(@__DIR__, "comparison_plots")

for group in comparison_groups
    is_hierarchical = (group.title == "Hierarchical vs Baseline")

    current_time_lim = is_hierarchical ? (0.0, 200.0) : y_limits[:time]
    current_sse_lim  = is_hierarchical ? (0.0, 10000.0) : y_limits[:sse]
    current_cost_lim = is_hierarchical ? (100.0, optimal_total_capex * 1.3) : y_limits[:costs]

    p_regret  = plot(title="Regret (%)", xlabel="Clusters"; ylims=y_limits[:regret],  f_settings...)
    p_time    = plot(title="Clustering Time (s)", xlabel="Clusters"; ylims=current_time_lim, f_settings...)
    p_lol_occ = plot(title="LoL Count",  xlabel="Clusters"; ylims=y_limits[:lol_occ], f_settings...)
    p_lol_sum = plot(title="Total LoL (MWh)",  xlabel="Clusters"; ylims=y_limits[:lol_sum], f_settings...)
    p_sse     = plot(title="SSE",        xlabel="Clusters"; ylims=current_sse_lim,     f_settings...)
    p_sil     = plot(title="Silhouette", xlabel="Clusters"; ylims=y_limits[:sil],     f_settings...)
    p_cost    = plot(title="Total Costs (€)",  xlabel="Clusters"; ylims=current_cost_lim,    f_settings...)

    hline!(p_regret,  [0.0], label="Optimal", color=:black, linestyle=:dash, linewidth=2)
    hline!(p_sse,     [0.0], label="Optimal", color=:black, linestyle=:dash, linewidth=2)
    hline!(p_sil,     [0.0], label="Optimal", color=:black, linestyle=:dash, linewidth=2)
    hline!(p_lol_occ, [length(optimal_lol)],   label="Optimal", color=:black, linestyle=:dash, linewidth=2)
    hline!(p_lol_sum, [sum(optimal_lol)],      label="Optimal", color=:black, linestyle=:dash, linewidth=2)
    hline!(p_cost,    [optimal_total_capex],   label="Optimal", color=:black, linestyle=:dash, linewidth=2)

    for m_id in group.ids
        !haskey(results_storage, m_id) && continue
        res     = results_storage[m_id]
        m_style = all_methods[m_id]

        avg_regret = get_avg(res.regrets)
        avg_time   = get_avg(res.times) ./ 1e9
        avg_sse    = get_avg(res.sses)
        avg_sil    = get_avg(res.silhouettes)
        raw_lol_occ = [[length(sd)                  for sd in seed_data] for seed_data in res.lols]
        raw_lol_sum = [[isempty(sd) ? 0.0 : sum(sd) for sd in seed_data] for seed_data in res.lols]
        avg_lol_occ = get_avg(raw_lol_occ)
        avg_lol_sum = get_avg(raw_lol_sum)
        avg_cost    = get_avg(res.investment_costs)

        min_regret,  max_regret  = get_min(res.regrets),        get_max(res.regrets)
        min_time,    max_time    = get_min(res.times) ./ 1e9,   get_max(res.times) ./ 1e9
        min_sse,     max_sse     = get_min(res.sses),           get_max(res.sses)
        min_sil,     max_sil     = get_min(res.silhouettes),    get_max(res.silhouettes)
        min_lol_occ, max_lol_occ = get_min(raw_lol_occ),        get_max(raw_lol_occ)
        min_lol_sum, max_lol_sum = get_min(raw_lol_sum),        get_max(raw_lol_sum)
        min_cost,    max_cost    = get_min(res.investment_costs), get_max(res.investment_costs)

        ribbon_regret  = (avg_regret  .- min_regret,  max_regret  .- avg_regret)
        ribbon_time    = (avg_time    .- min_time,    max_time    .- avg_time)
        ribbon_sse     = (avg_sse     .- min_sse,     max_sse     .- avg_sse)
        ribbon_sil     = (avg_sil     .- min_sil,     max_sil     .- avg_sil)
        ribbon_lol_occ = (avg_lol_occ .- min_lol_occ, max_lol_occ .- avg_lol_occ)
        ribbon_lol_sum = (avg_lol_sum .- min_lol_sum, max_lol_sum .- avg_lol_sum)
        ribbon_cost    = (avg_cost    .- min_cost,    max_cost    .- avg_cost)

        base_args = (label=m_style.label, color=m_style.color, linestyle=m_style.style,
                     linewidth=2, marker=m_style.marker, markersize=3, fillalpha=0.12)

        plot!(p_regret,  steps, avg_regret;   ribbon=ribbon_regret,  base_args...)
        plot!(p_time,    steps, avg_time;     ribbon=ribbon_time,    base_args...)
        plot!(p_sse,     steps, avg_sse;      ribbon=ribbon_sse,     base_args...)
        plot!(p_sil,     steps, avg_sil;      ribbon=ribbon_sil,     base_args...)
        plot!(p_lol_occ, steps, avg_lol_occ;  ribbon=ribbon_lol_occ, base_args...)
        plot!(p_lol_sum, steps, avg_lol_sum;  ribbon=ribbon_lol_sum, base_args...)
        plot!(p_cost,    steps, avg_cost;     ribbon=ribbon_cost,    base_args...)
    end

    group_dir = joinpath(PLOTS_DIR, replace(lowercase(group.title), " " => "_"))
    mkpath(group_dir)

    legend_plot = plot(; legend=:inside, grid=false, framestyle=:none, ticks=nothing,
                       legendfontsize=10, size=(400, 250), foreground_color_legend=nothing)
    plot!(legend_plot, [NaN], [NaN]; label="Optimal", color=:black, linestyle=:dash, linewidth=2)
    for m_id in group.ids
        haskey(all_methods, m_id) || continue
        ms = all_methods[m_id]
        plot!(legend_plot, [NaN], [NaN]; label=ms.label, color=ms.color,
              linestyle=ms.style, linewidth=2, marker=ms.marker, markersize=4)
    end

    panels = (regret=p_regret, time=p_time, sse=p_sse, silhouette=p_sil,
              lol_count=p_lol_occ, lol_sum=p_lol_sum, costs=p_cost, legend=legend_plot)

    for (name, plt) in pairs(panels)
        savefig(plt, joinpath(group_dir, "$(name).png"))
    end

    comparison_dashboard = plot(
        p_regret, p_time, p_sse, p_sil, p_lol_occ, p_lol_sum, p_cost, legend_plot;
        layout=(2, 4), size=(1500, 400),
        plot_title=group.title, plot_titlefontsize=15,
    )
    savefig(comparison_dashboard, joinpath(group_dir, "dashboard.png"))

    for (name, plt) in pairs(panels)
        name == :legend && continue
        xlims!(plt, (0.0, 40.0))

        if name == :regret
            ylims!(plt, (0.0, 20.0))
        elseif name == :time
            ylims!(plt, is_hierarchical ? (0.0, 200.0) : (0.0, 3.0))
        elseif name == :sse
            ylims!(plt, is_hierarchical ? (0.0, 10000.0) : y_limits[:sse])
        elseif name == :costs
            ylims!(plt, is_hierarchical ? (100.0, optimal_total_capex * 1.3) : y_limits[:costs])
        end

        savefig(plt, joinpath(group_dir, "$(name)_zoomed.png"))
    end

    comparison_dashboard_zoomed = plot(
        p_regret, p_time, p_sse, p_sil, p_lol_occ, p_lol_sum, p_cost, legend_plot;
        layout=(2, 4), size=(1500, 400),
        plot_title="$(group.title) (Zoomed View)", plot_titlefontsize=15,
    )
    savefig(comparison_dashboard_zoomed, joinpath(group_dir, "dashboard_zoomed.png"))

    println("Saved $(length(panels)*2 - 1) panels + 2 dashboards to: $group_dir")
end

seed_data = results_storage[:my_kmeans].asset_capacities
all_runs_matrix = hcat(vcat(seed_data...)...)

grand_asset_averages = vec(mean(all_runs_matrix, dims=2))

grand_asset_std = vec(std(all_runs_matrix, dims=2))
x_indices = 1:length(asset_names)

p_grouped_bar_avg = bar(
    x_indices .- 0.15,
    benchmark_asset_solutions,
    bar_width = 0.3,
    label = "Benchmark (Full Year)",
    color = :blue,
    alpha = 0.45,
    title = "Asset Capacities: Full Year vs. Step-Average Portfolio",
    ylabel = "Capacity Solution (MW)",
    xlabel = "Asset Class",
    xticks = (x_indices, asset_names),
    legend = :topleft,
    legendfontsize = 14,

    xrotation = 15,

    grid = :y,
    titlefontsize = 15,
    guidefontsize = 20,

    xtickfontsize = 18,
    ytickfontsize = 14,

    size = (900, 500),
    margin = 15Plots.mm,
    bottom_margin = 25Plots.mm,
)

bar!(
    p_grouped_bar_avg,
    x_indices .+ 0.15,
    grand_asset_averages,
    bar_width = 0.3,
    label = "Clustered (Experiment Average)",
    color = :red,
    alpha = 0.85,
    yerror = grand_asset_std,
    errorbar_color = :black,
    errorbar_linewidth = 1.5
)
