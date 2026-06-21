OUTPUT_DIR = joinpath(@__DIR__, "results")

function next_run_dir()
    mkpath(OUTPUT_DIR)
    i = 1
    while isdir(joinpath(OUTPUT_DIR, "run_$i")); i += 1; end
    d = joinpath(OUTPUT_DIR, "run_$i"); mkpath(d); return d
end

run_dir = next_run_dir()

open(joinpath(run_dir, "per_seed_metrics.csv"), "w") do io
    println(io, "method,seed,clusters,regret_pct,time_s,sse,silhouette,investment_cost")
    for m in methods
        res = results_storage[m.id]
        for s in 1:length(res.regrets), i in eachindex(steps)
            println(io, join((m.id, s, steps[i],
                              res.regrets[s][i],
                              res.times[s][i] / 1e9,
                              res.sses[s][i],
                              res.silhouettes[s][i],
                              res.investment_costs[s][i]), ","))
        end
    end
end

open(joinpath(run_dir, "per_seed_lol.csv"), "w") do io
    println(io, "method,seed,clusters,lol_value")
    for m in methods
        res = results_storage[m.id]
        for s in 1:length(res.lols), i in eachindex(steps), v in res.lols[s][i]
            println(io, join((m.id, s, steps[i], v), ","))
        end
    end
end

open(joinpath(run_dir, "per_seed_asset_capacities.csv"), "w") do io
    println(io, "method,seed,clusters,asset_index,asset,capacity")
    for m in methods
        res = results_storage[m.id]
        for s in 1:length(res.asset_capacities), i in eachindex(steps)
            caps = res.asset_capacities[s][i]
            for a in eachindex(caps)
                name = a <= length(asset_names) ? asset_names[a] : "asset_$a"
                println(io, join((m.id, s, steps[i], a, name, caps[a]), ","))
            end
        end
    end
end

open(joinpath(run_dir, "benchmark_full_year.csv"), "w") do io
    println(io, "clusters,cost,total_capex,lol_occurrences,lol_sum")
    println(io, join((1095, C_full, optimal_total_capex,
                      length(optimal_lol), sum(optimal_lol)), ","))
end
open(joinpath(run_dir, "benchmark_lol.csv"), "w") do io
    println(io, "lol_value")
    for v in optimal_lol; println(io, v); end
end
open(joinpath(run_dir, "benchmark_assets.csv"), "w") do io
    println(io, "asset_index,asset,benchmark_capacity")
    for i in eachindex(asset_names)
        println(io, join((i, asset_names[i], benchmark_asset_solutions[i]), ","))
    end
end

for m in methods
    res = results_storage[m.id]
    avg_lol_occ = get_avg([[length(sd)                  for sd in sd2] for sd2 in res.lols])
    avg_lol_sum = get_avg([[isempty(sd) ? 0.0 : sum(sd) for sd in sd2] for sd2 in res.lols])
    open(joinpath(run_dir, "avg_$(m.id).csv"), "w") do io
        println(io, "clusters,regret_pct,time_s,sse,silhouette,lol_occurrences,lol_sum,investment_cost")
        ar, at, as, asi, ai = get_avg(res.regrets), get_avg(res.times)./1e9,
                              get_avg(res.sses), get_avg(res.silhouettes), get_avg(res.investment_costs)
        for i in eachindex(steps)
            println(io, join((steps[i], ar[i], at[i], as[i], asi[i],
                              avg_lol_occ[i], avg_lol_sum[i], ai[i]), ","))
        end
    end
end

println("Per-seed CSV results saved to $run_dir")


# # load_results.jl
# # ---------------------------------------------------------------------------
# # Reconstruct `results_storage` (and the benchmark baselines) from a run folder
# # saved by the per-seed CSV exporter, so you can re-plot / analyse without
# # re-running the optimization.
# #
# # Usage:
# #   include("load_results.jl")          # populates the globals below
# #   # then paste your styled `methods = [...]` vector and run your plotting block
# # ---------------------------------------------------------------------------

# using Statistics

# RUN_DIR = joinpath(@__DIR__, "results", "run_1")   # <-- point this at the run you want

# # Same averaging helper your main script uses (handy for analysis after loading).
# get_avg(data_list) = vec(mean(hcat(data_list...), dims=2))

# # Minimal CSV reader (no CSV.jl needed). Returns (header, rows) as SubString vectors.
# function _readcsv(path)
#     lines  = readlines(path)
#     header = split(lines[1], ",")
#     rows   = [split(l, ",") for l in lines[2:end] if !isempty(strip(l))]
#     return header, rows
# end

# function load_results_storage(run_dir)
#     _, mrows = _readcsv(joinpath(run_dir, "per_seed_metrics.csv"))
#     method_ids = unique(Symbol.(getindex.(mrows, 1)))
#     seeds      = sort(unique(parse.(Int, getindex.(mrows, 2))))
#     steps_back = sort(unique(parse.(Int, getindex.(mrows, 3))))
#     step_idx   = Dict(c => i for (i, c) in enumerate(steps_back))
#     seed_pos   = Dict(s => i for (i, s) in enumerate(seeds))
#     nsteps     = length(steps_back)

#     rs = Dict(mid => (
#         regrets          = [fill(NaN, nsteps) for _ in seeds],
#         times            = [fill(NaN, nsteps) for _ in seeds],
#         sses             = [fill(NaN, nsteps) for _ in seeds],
#         silhouettes      = [fill(NaN, nsteps) for _ in seeds],
#         lols             = [[Float64[] for _ in 1:nsteps] for _ in seeds],
#         investment_costs = [fill(NaN, nsteps) for _ in seeds],
#         asset_capacities = [[Float64[] for _ in 1:nsteps] for _ in seeds],
#     ) for mid in method_ids)

#     # scalar metrics
#     for r in mrows
#         mid = Symbol(r[1]); s = seed_pos[parse(Int, r[2])]; i = step_idx[parse(Int, r[3])]
#         rs[mid].regrets[s][i]          = parse(Float64, r[4])
#         rs[mid].times[s][i]            = parse(Float64, r[5]) * 1e9   # s -> ns (matches in-memory units)
#         rs[mid].sses[s][i]             = parse(Float64, r[6])
#         rs[mid].silhouettes[s][i]      = parse(Float64, r[7])
#         rs[mid].investment_costs[s][i] = parse(Float64, r[8])
#     end

#     # Loss-of-Load detail
#     lp = joinpath(run_dir, "per_seed_lol.csv")
#     if isfile(lp)
#         _, lrows = _readcsv(lp)
#         for r in lrows
#             mid = Symbol(r[1]); s = seed_pos[parse(Int, r[2])]; i = step_idx[parse(Int, r[3])]
#             push!(rs[mid].lols[s][i], parse(Float64, r[4]))
#         end
#     end

#     # asset capacities (asset name may contain commas: index = field 4, capacity = last field)
#     ap = joinpath(run_dir, "per_seed_asset_capacities.csv")
#     if isfile(ap)
#         _, arows = _readcsv(ap)
#         tmp = Dict{Tuple{Symbol,Int,Int}, Dict{Int,Float64}}()
#         for r in arows
#             mid = Symbol(r[1]); s = seed_pos[parse(Int, r[2])]; i = step_idx[parse(Int, r[3])]
#             get!(tmp, (mid, s, i), Dict{Int,Float64}())[parse(Int, r[4])] = parse(Float64, r[end])
#         end
#         for ((mid, s, i), d) in tmp
#             n = maximum(keys(d))
#             rs[mid].asset_capacities[s][i] = [get(d, a, NaN) for a in 1:n]
#         end
#     end

#     return rs, steps_back, seeds, method_ids
# end

# function load_benchmark(run_dir)
#     _, brows = _readcsv(joinpath(run_dir, "benchmark_full_year.csv"))
#     b = brows[1]                          # clusters,cost,total_capex,lol_occurrences,lol_sum
#     C_full              = parse(Float64, b[2])
#     optimal_total_capex = parse(Float64, b[3])

#     optimal_lol = Float64[]
#     lp = joinpath(run_dir, "benchmark_lol.csv")
#     if isfile(lp)
#         _, lrows = _readcsv(lp)
#         optimal_lol = [parse(Float64, r[1]) for r in lrows]
#     end

#     asset_names = String[]; benchmark_asset_solutions = Float64[]
#     ap = joinpath(run_dir, "benchmark_assets.csv")
#     if isfile(ap)
#         _, arows = _readcsv(ap)           # asset_index,asset,benchmark_capacity
#         for r in sort(arows; by = x -> parse(Int, x[1]))
#             push!(asset_names, join(r[2:end-1], ","))     # rejoin name in case it had commas
#             push!(benchmark_asset_solutions, parse(Float64, r[end]))
#         end
#     end
#     return C_full, optimal_total_capex, optimal_lol, asset_names, benchmark_asset_solutions
# end

# # --- populate globals (same names your plotting block expects) ---------------
# results_storage, steps, seeds, method_ids = load_results_storage(RUN_DIR)
# C_full, optimal_total_capex, optimal_lol, asset_names, benchmark_asset_solutions =
#     load_benchmark(RUN_DIR)

# println("Loaded from $RUN_DIR")
# println("  methods : ", join(string.(method_ids), ", "))
# println("  seeds   : ", length(seeds))
# println("  steps   : ", length(steps), " cluster sizes (", first(steps), " … ", last(steps), ")")
