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
Random.seed!(42)

connection = DBInterface.connect(DuckDB.DB)
input_dir = "my-awesome-energy-system/tutorial-4"
output_dir = "my-awesome-energy-system/tutorial-4/results"

TIO.read_csv_folder(connection, input_dir)

# DBInterface.execute(connection, "ALTER TABLE rep_periods_data ALTER milestone_year SET DEFAULT 2030")

TEM.populate_with_defaults!(connection)

energy_problem =
    TEM.run_scenario(connection; output_folder=output_dir)


    using Plots

zoom_settings = (
    titlefontsize  = 13,
    guidefontsize  = 11,
    tickfontsize   = 9,
    legend         = false,
    grid           = :both,
    linewidth      = 15.0,
    markersize     = 0,
    size           = (600, 200)
)

zoom_x_limit = (0, 100)
zoom_y_limit = (0.0, 5.0)      

for group in comparison_groups
    p_zoom = plot(
        title  = "$(group.title) (Zoomed)",
        xlabel = "Number of Clusters",
        ylabel = "Regret (%)";
        xlims  = zoom_x_limit,
        ylims  = zoom_y_limit,
        zoom_settings...
    )

    hline!(p_zoom, [0.0], color=:black, linestyle=:dash, linewidth=2)

    for m_id in group.ids
        !haskey(results_storage, m_id) && continue
        res     = results_storage[m_id]
        m_style = all_methods[m_id]

        avg_regret = get_avg(res.regrets)

        plot!(
            p_zoom,
            steps,
            avg_regret;
            color     = m_style.color,
            linestyle = m_style.style
        )
    end

    group_dir = joinpath(PLOTS_DIR, replace(lowercase(group.title), " " => "_"))
    mkpath(group_dir)

    zoom_filename = joinpath(group_dir, "regret_zoomed_strip_5percent.png")
    savefig(p_zoom, zoom_filename)
    println("Saved 5% widescreen zoom strip to: $zoom_filename")
end
