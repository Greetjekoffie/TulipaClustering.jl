using CSV
using DataFrames

df_imported = CSV.read("tulipa_clustering_results.csv", DataFrame)

function parse_serialized_vector(val)
    if val isa Number return [Float64(val)] end
    if val isa AbstractVector{<:Number} return Vector{Float64}(val) end

    str_val = string(val)
    number_pattern = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
    matches = collect(eachmatch(number_pattern, str_val))

    if isempty(matches)
        return Float64[]
    end
    return [parse(Float64, m.match) for m in matches]
end

function parse_asset_capacities(val, chunk_size=7)
    flat_numbers = parse_serialized_vector(val)

    if isempty(flat_numbers)
        return Vector{Float64}[]
    end

    return [flat_numbers[i:i+chunk_size-1] for i in 1:chunk_size:length(flat_numbers)]
end

results_storage = Dict()

for sub_df in groupby(df_imported, :method_id)
    raw_id = sub_df.method_id[1]
    method_key = Symbol(lowercase(strip(string(raw_id))))

    all_rows_capacities = [parse_asset_capacities(x, 7) for x in sub_df.asset_capacity]

    giant_flat_array = reduce(vcat, [parse_serialized_vector(x) for x in sub_df.asset_capacity])

    chunk_size = 7
    split_up_capacities = [
        giant_flat_array[i:i+chunk_size-1]
        for i in 1:chunk_size:length(giant_flat_array)
    ]

    results_storage[method_key] = (
        regrets          = reduce(vcat, [parse_serialized_vector(x) for x in sub_df.regret]),
        times            = reduce(vcat, [parse_serialized_vector(x) for x in sub_df.time]),
        sses             = reduce(vcat, [parse_serialized_vector(x) for x in sub_df.sse]),
        silhouettes      = reduce(vcat, [parse_serialized_vector(x) for x in sub_df.silhouette]),
        lols             = reduce(vcat, [parse_serialized_vector(x) for x in sub_df.lol]),
        investment_costs = reduce(vcat, [parse_serialized_vector(x) for x in sub_df.investment_cost]),


        asset_capacities = split_up_capacities
    )
end

println("📖 Successfully imported and partitioned results_storage!")
