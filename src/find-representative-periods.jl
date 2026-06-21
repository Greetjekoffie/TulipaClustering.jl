using Debugger
using Random
"""
  find_representative_periods(
    clustering_data,
    n_rp;
    drop_incomplete_last_period = false,
    method = :k_means,
    distance = SqEuclidean(),
    initial_representatives = DataFrame(),
    layout = ProfilesTableLayout(),
    kwargs...,
  )

Finds representative periods via data clustering. Honors custom column names via
`layout` (defaults to `(:period, :timestep, :value)`).

Arguments
  - `clustering_data`: long-format data to cluster.
  - `n_rp`: number of representative periods to find.
  - `drop_incomplete_last_period`: controls how the last period is treated if it
    is not complete: if this parameter is set to `true`, the incomplete period
    is dropped and the weights are rescaled accordingly; otherwise, clustering
    is done for `n_rp - 1` periods, and the last period is added as a special
    shorter representative period.
  - `method`: clustering method to use `:k_means`, `:k_medoids`, `:convex_hull`, `:convex_hull_with_null`, or `:conical_hull`.
  - `distance`: semimetric used to measure distance between data points.
  - `initial_representatives`: dataframe of initial RPs. It must use the same key
    columns and follow the same `layout` as `clustering_data`. For hull methods the
    RPs are prepended before clustering; for `:k_means`/`:k_medoids` they are appended
    after clustering.
  - `layout`: `ProfilesTableLayout` describing the column names.
  - other named arguments are forwarded to the clustering method.

# Returns

Returns a `ClusteringResult` with:
  - `profiles::DataFrame`: Long-format representative profiles with columns
    `:rep_period`, `layout.timestep`, all key columns (`auxiliary_data.key_columns`),
    and `layout.value`.
  - `weight_matrix::SparseMatrixCSC{Float64,Int}` (or dense `Matrix{Float64}`):
    rows correspond to source periods and columns to representative periods; entry
    `(p, r)` is the weight of period `p` assigned to representative `r`.
    If the last period is incomplete and `drop_incomplete_last_period` is false,
    it maps to its own representative column with its specific weight; if dropped,
    it is excluded from the rows.
  - `clustering_matrix::Matrix{Float64}`: The feature-by-period matrix used for
    clustering (features are derived from `layout.timestep` crossed with key columns).
  - `rp_matrix::Matrix{Float64}`: The representative profiles in matrix form
    (same feature layout as `clustering_matrix`).
  - `auxiliary_data::AuxiliaryClusteringData`: Auxiliary metadata such as
    `key_columns`, `period_duration`, `last_period_duration`, `n_periods`, and
    (for applicable methods) `medoids` indices.

# Examples

Finding two representatives using default values:
```
julia> df = DataFrame(
           period = kron(1:4, ones(Int, 2)),
           timestep = repeat(1:2, 4),
           profile = "A",
           value = 1:8,
         )

julia> res = TulipaClustering.find_representative_periods(df, 2)
```

Finding two representatives using k-medoids and a custom layout:
```
julia> layout = ProfilesTableLayout(; period = :p, timestep = :ts, value = :val)

julia> df = DataFrame(
           p = kron(1:4, ones(Int, 2)),
           ts = repeat(1:2, 4),
           profile = "A",
           val = 1:8,
         )

julia> res = TulipaClustering.find_representative_periods(df, 2; method = :k_medoids, layout)
```
"""
function find_representative_periods(
    clustering_data::AbstractDataFrame,
    n_rp::Int;
    drop_incomplete_last_period::Bool = false,
    method::Symbol = :k_means,
    distance::SemiMetric = SqEuclidean(),
    initial_representatives::AbstractDataFrame = DataFrame(),
    layout::ProfilesTableLayout = ProfilesTableLayout(),
    kwargs...,
)
    # 1. Check that the number of RPs makes sense. The first check can be done immediately,
    # The second check is done after we compute the auxiliary data
    if n_rp < 1
        throw(
            ArgumentError(
                "The number of representative periods is $n_rp but has to be at least 1.",
            ),
        )
    end

    # Find auxiliary data and pre-compute additional constants that are used multiple times alter
    aux = find_auxiliary_data(clustering_data; layout)
    n_periods = aux.n_periods

    if n_rp > n_periods
        throw(
            ArgumentError(
                "The number of representative periods exceeds the total number of periods, $n_rp > $n_periods.",
            ),
        )
    end

    if drop_incomplete_last_period && n_rp > n_periods - 1
        throw(
            ArgumentError(
                "The number of representative periods exceeds the total number of complete periods when dropping the last incomplete period, $n_rp > $(n_periods - 1).",
            ),
        )
    end

    has_incomplete_last_period = aux.last_period_duration ≠ aux.period_duration
    is_last_period_excluded = has_incomplete_last_period && !drop_incomplete_last_period
    n_complete_periods = has_incomplete_last_period ? n_periods - 1 : n_periods

    # Check that the initial representatives are compatible with the clustering data
    if !isempty(initial_representatives)
        validate_initial_representatives(
            initial_representatives,
            clustering_data,
            aux,
            is_last_period_excluded,
            n_rp,
            layout,
        )
        i_rp = maximum(initial_representatives.period) # number of provided representative periods
    else
        i_rp = 0
    end

    # 2. Find the weights of the two types of periods and pre-build the weight matrix.
    # We assume that the only period that can be incomplete (i.e., has a duration
    # that is less than aux.period_duration) is the very last one. All other periods
    # are complete periods.
    complete_period_weight, incomplete_period_weight = find_period_weights(
        aux.period_duration,
        aux.last_period_duration,
        n_periods,
        drop_incomplete_last_period,
    )

    # In both cases, the weights of the complete periods will be found after clustering.
    if is_last_period_excluded
        weight_matrix = sparse([n_periods], [n_rp], [incomplete_period_weight])
        n_rp -= 1  # incomplete last period becomes its own representative, exclude it from clustering
    else
        weight_matrix = spzeros(n_complete_periods, n_rp)
    end

    # 3. Build the clustering matrix
    clustering_matrix, keys, n_rp = _build_clustering_matrix(
        clustering_data,
        n_rp,
        initial_representatives,
        i_rp,
        method,
        aux,
        n_complete_periods,
        layout,
    )

    # 4. Do the clustering, now that the data is transformed into a matrix
    clustering_matrix, rp_matrix, assignments = _compute_representatives_from_matrix(
        clustering_matrix,
        n_rp,
        initial_representatives,
        i_rp,
        method,
        aux,
        n_complete_periods,
        distance;
        kwargs...,
    )

    # 5. Reinterpret the clustering results into a format we need
    rp_df, weight_matrix, rp_matrix = _reinterpret_clustering_results(
        clustering_data,
        clustering_matrix,
        keys,
        rp_matrix,
        n_rp,
        initial_representatives,
        i_rp,
        method,
        aux,
        n_complete_periods,
        n_periods,
        complete_period_weight,
        weight_matrix,
        is_last_period_excluded,
        distance,
        layout,
        assignments
    )

    return ClusteringResult(rp_df, weight_matrix, clustering_matrix, rp_matrix, aux)
end

function _build_clustering_matrix(
    clustering_data,
    n_rp,
    initial_representatives,
    i_rp,
    method,
    aux,
    n_complete_periods,
    layout,
)
    period_col = layout.period
    if method in [:k_means, :k_medoids] && !isempty(initial_representatives)
        # If clustering is k-means or k-medoids we remove amount of initial representatives from n_rp
        n_rp -= i_rp
        clustering_matrix, keys = df_to_matrix_and_keys(
            clustering_data[clustering_data[!, period_col] .≤ n_complete_periods, :],
            aux.key_columns;
            layout,
        )

    elseif method in [:convex_hull, :convex_hull_with_null, :conical_hull] &&
           !isempty(initial_representatives)
        # If clustering is one of the hull methods, we add initial representatives to the clustering matrix in front
        updated_clustering_data = deepcopy(clustering_data)
        updated_clustering_data[!, period_col] =
            updated_clustering_data[!, period_col] .+ i_rp
        clustering_data = vcat(initial_representatives, updated_clustering_data)

        clustering_matrix, keys = df_to_matrix_and_keys(
            clustering_data[
                clustering_data[
                    !,
                    period_col,
                ] .≤ (n_complete_periods + maximum(
                    initial_representatives[!, period_col],
                )),
                :,
            ],
            aux.key_columns;
            layout,
        )
    else
        clustering_matrix, keys = df_to_matrix_and_keys(
            clustering_data[clustering_data[!, period_col] .≤ n_complete_periods, :],
            aux.key_columns;
            layout,
        )
    end
    return clustering_matrix, keys, n_rp
end

function _compute_representatives_from_matrix(
    clustering_matrix,
    n_rp,
    initial_representatives,
    i_rp,
    method,
    aux,
    n_complete_periods,
    distance;
    seed = 1,
    layer_selection = :pareto,
    kwargs...,
)
    Random.seed!(seed)
    if n_rp == 0 # If due to the additional representatives we have no clustering, create an empty placeholder
        rp_matrix = nothing
        assignments = Int[]
    elseif method ≡ :k_means
        # Do the clustering
        kmeans_result = kmeans(clustering_matrix, n_rp; distance, kwargs...)

        # Reinterpret the results
        rp_matrix = kmeans_result.centers
        assignments = kmeans_result.assignments
    elseif method ≡ :my_k_means
        k_means_assignments,centroids = my_k_means(clustering_matrix, n_rp, distance)

        rp_matrix = centroids
        assignments = k_means_assignments
    elseif method ≡ :my_k_medoids
        clustering_matrix_copy = deepcopy(clustering_matrix)
        kmedoids_result, final_matrix = my_kmedoids(clustering_matrix_copy, n_rp, distance, layer_selection = layer_selection, kwargs...)

        rp_matrix = final_matrix[:, kmedoids_result.medoids]

        # CHANGE WHEN USING LESS OR MORE YEARS (3 years)
        assignments = kmedoids_result.assignments[1:1095]

        # Empty clusters could arise from this k-medoids implimentation,
        # and Tulipa does not allow empty clusters, so we need to fix them
        # by reassigning some points from the closest clusters that have more
        # than 1 point assigned to them
        counts = [count(==(i), assignments) for i in 1:n_rp]
        empty_clusters = findall(x -> x == 0, counts)

        for ec in empty_clusters

            dist_to_ec = [(j, distance(clustering_matrix_copy[:, j], rp_matrix[:, ec])) for j in 1:365]
            sort!(dist_to_ec, by = x -> x[2])

            for (day_idx, d) in dist_to_ec
                current_cluster = assignments[day_idx]
                if count(==(current_cluster), assignments) > 1
                    assignments[day_idx] = ec
                    break
                end
            end
        end

    elseif method in (:k_medoids, :k_medoids_wc)
        # Do the clustering
        # k-medoids uses distance matrix instead of clustering matrix
        distance_matrix = pairwise(distance, clustering_matrix; dims = 2)
        kmedoids_result = kmedoids(distance_matrix, n_rp; kwargs...)

        # Reinterpret the results
        rp_matrix = clustering_matrix[:, kmedoids_result.medoids]
        assignments = kmedoids_result.assignments
        aux.medoids = kmedoids_result.medoids
    elseif method ≡ :convex_hull
        # Do the clustering, with initial indices if provided
        initial_indices = if !isempty(initial_representatives)
            collect(1:i_rp)
        else
            nothing
        end
        hull_indices = greedy_convex_hull(
            clustering_matrix;
            initial_indices = initial_indices,
            n_points = n_rp,
            distance,
            kwargs...,
        )

        # Reinterpret the results
        rp_matrix = clustering_matrix[:, hull_indices]
        assignments = [
            argmin([
                distance(clustering_matrix[:, h], clustering_matrix[:, p + i_rp]) for
                h in hull_indices
            ]) for p in 1:n_complete_periods
        ]
        clustering_matrix = clustering_matrix[:, (i_rp + 1):end]
        aux.medoids = hull_indices
    elseif method ≡ :convex_hull_with_null
        # Check if we can add null to the clustering matrix. The distance to null can
        # be undefined, e.g., for the cosine distance.
        is_distance_to_zero_undefined =
            isnan(distance(zeros(size(clustering_matrix, 1), 1), clustering_matrix[:, 1]))

        if is_distance_to_zero_undefined
            throw(
                ArgumentError(
                    "cannot add null to the clustering data because distance to it is undefined",
                ),
            )
        end

        # Add null to the clustering matrix
        matrix = [zeros(size(clustering_matrix, 1), 1) clustering_matrix]

        # Do the clustering
        hull_indices = greedy_convex_hull(
            matrix;
            n_points = n_rp + 1,
            distance,
            initial_indices = collect(1:(i_rp + 1)),
            kwargs...,
        )

        # Remove null from the beginning and shift all indices by one
        popfirst!(hull_indices)
        hull_indices .-= 1

        # Reinterpret the results
        rp_matrix = clustering_matrix[:, hull_indices]
        assignments = [
            argmin([
                distance(clustering_matrix[:, h], clustering_matrix[:, p + i_rp]) for
                h in hull_indices
            ]) for p in 1:n_complete_periods
        ]
        clustering_matrix = clustering_matrix[:, (i_rp + 1):end]

        aux.medoids = hull_indices
    elseif method ≡ :conical_hull
        # Do a gnomonic projection (normalization) of the data
        normal_vector = vec(mean(clustering_matrix; dims = 2))
        normalize!(normal_vector)
        projection_coefficients = [
            1.0 / dot(normal_vector, clustering_matrix[:, j]) for
            j in axes(clustering_matrix, 2)
        ]
        projected_matrix = [
            clustering_matrix[i, j] * projection_coefficients[j] for
            i in axes(clustering_matrix, 1), j in axes(clustering_matrix, 2)
        ]

        initial_indices = if !isempty(initial_representatives)
            collect(1:i_rp)
        else
            nothing
        end

        hull_indices = greedy_convex_hull(
            projected_matrix;
            n_points = n_rp,
            distance,
            mean_vector = normal_vector,
            initial_indices = initial_indices,
            kwargs...,
        )

        # Reinterpret the results
        rp_matrix = clustering_matrix[:, hull_indices]

        assignments = [
            argmin([
                distance(clustering_matrix[:, h], clustering_matrix[:, p + i_rp]) for
                h in hull_indices
            ]) for p in 1:n_complete_periods
        ]
        clustering_matrix = clustering_matrix[:, (i_rp + 1):end]
    elseif method ≡ :my_hierarchical_ward
        centroids, memberships = my_hierarchical_clustering_ward(clustering_matrix, n_rp)

        rp_matrix = centroids
        assignments = memberships
    else
        throw(ArgumentError("Clustering method is not supported"))
    end

    return clustering_matrix, rp_matrix, assignments
end

function _reinterpret_clustering_results(
    clustering_data,
    clustering_matrix,
    keys,
    rp_matrix,
    n_rp,
    initial_representatives,
    i_rp,
    method,
    aux,
    n_complete_periods,
    n_periods,
    complete_period_weight,
    weight_matrix,
    is_last_period_excluded,
    distance,
    layout,
    assignments
)
    period_col = layout.period
    # First, convert the matrix data back to dataframes using the previously saved key columns
    rp_df = if rp_matrix ≡ nothing
        nothing
    else
        matrix_and_keys_to_df(rp_matrix, keys; layout)
    end

    # In case of initial representatives and a non hull method, we add them now
    if !isempty(initial_representatives) && method in [:k_means, :k_medoids]
        representatives_to_add = select!(
            initial_representatives,
            period_col => :rep_period,
            aux.key_columns...,
            layout.value,
        )
        representatives_to_add.rep_period .= representatives_to_add.rep_period .+ n_rp
        rp_df = if rp_df === nothing
            representatives_to_add
        else
            vcat(rp_df, representatives_to_add)
        end
        rename!(rp_df, :rep_period => period_col)
        rp_matrix, keys = df_to_matrix_and_keys(rp_df, aux.key_columns; layout)
        rename!(rp_df, period_col => :rep_period)
        n_rp += i_rp
    end

    # TODO: Verify with Greg if we need this inconditional replacement of assignments or not (it seems like a missing if here)
    # I COMMENTED THIS OUT TO STOP ASSIGNMENTS BEING RESET
    # assignments = [
    #     argmin([
    #         distance(clustering_matrix[:, p], rp_matrix[:, r]) for r in axes(rp_matrix, 2)
    #     ]) for p in 1:n_complete_periods
    # ]

    for (p, rp) in enumerate(assignments)
        weight_matrix[p, rp] = complete_period_weight
    end

    # Next, re-append the last period if it was excluded from clustering
    if is_last_period_excluded
        n_rp += 1
        append_period_from_source_df_as_rp!(
            rp_df;
            source_df = clustering_data,
            period = n_periods,
            rp = n_rp,
            key_columns = aux.key_columns,
            layout = layout,
        )
        if method ≡ :k_medoids
            append!(aux.medoids, n_complete_periods + 1)
        end
    end

    return rp_df, weight_matrix, rp_matrix
end


function find_worst_case(points::Matrix{Float64}, clustering_matrix::Matrix{Float64})
    # Create a worst-case point based off Elgersma's literature, extended to 24 hour periods
    demand_profile_rows = 1 : 24

    # Get the demand hours for the full day from all points in the cluster
    reference_profile = points[demand_profile_rows, :]

    # For each demand hour accross all days, get the maximum
    max_demands = maximum(reference_profile, dims=2)

    num_features = div(size(clustering_matrix, 1), 24)
    min_ratios = Vector{Float64}(undef, num_features*24)

    # The first 24 rows of the worst-case point are just the max demand for each hour
    min_ratios[1:24] = max_demands

    # For each energy availability profile, get the minimum ratio
    # of the point's value to the reference profile's value for each hour,
    # and multiply it by the max demand for that hour to get the worst-case energy availability profile
    for j in 1:num_features-1
        feature_rows = (j)*24+1 : (j+1)*24

        epsilon = 1e-8
        ratios = points[feature_rows, :] ./ (reference_profile .+ epsilon)
        min_ratios[feature_rows] = minimum(ratios; dims=2) .* max_demands
    end

    return min_ratios
end

function my_hierarchical_clustering_ward(data::Matrix{Float64}, k_target::Int)
    n_days = size(data, 2)

    # Initialize trackers for statistical means, element sets, and active cluster tracking
    true_means = Dict(i => Vector{Float64}(data[:, i]) for i in 1:n_days)
    memberships = Dict(i => [i] for i in 1:n_days)
    active_ids = collect(keys(true_means))
    next_id = n_days + 1

    # Initialize worst-case tracking profiles for each individual day
    custom_profiles = Dict(i => Vector{Float64}(data[:, i]) for i in 1:n_days)

    # Iteratively merge clusters until the target number of representative days is met
    while length(active_ids) > k_target
        min_dist = Inf
        pair = (0, 0)

        # Find the pair of active clusters that minimizes the Ward variance criterion
        for i in 1:length(active_ids), j in (i+1):length(active_ids)
            id_a, id_b = active_ids[i], active_ids[j]

            n_a = length(memberships[id_a])
            n_b = length(memberships[id_b])

            sq_euclidean = sum((true_means[id_a] .- true_means[id_b]).^2)

            # Calculate standard Ward's linkage distance increment
            d_ward = (n_a * n_b / (n_a + n_b)) * sq_euclidean

            if d_ward < min_dist
                min_dist = d_ward
                pair = (id_a, id_b)
            end
        end

        id_1, id_2 = pair

        # Merge lists and recalculate the mean
        new_members = vcat(memberships[id_1], memberships[id_2])
        new_mean = vec(mean(data[:, new_members], dims=2))

        # Select the combined worst-case profile representation for the newly formed cluster
        new_profile = find_worst_case(hcat(custom_profiles[id_1], custom_profiles[id_2]), data)

        # Register the new cluster features under a new unique identifier
        true_means[next_id] = new_mean
        custom_profiles[next_id] = new_profile
        memberships[next_id] = new_members

        # Clean up the tracking structures by deleting the obsolete merged sub-clusters
        delete!(true_means, id_1); delete!(true_means, id_2)
        delete!(custom_profiles, id_1); delete!(custom_profiles, id_2)
        delete!(memberships, id_1); delete!(memberships, id_2)

        # Update the active ID pool with the new cluster identifier
        filter!(x -> x != id_1 && x != id_2, active_ids)
        push!(active_ids, next_id)
        next_id += 1
    end

    final_ids = sort(active_ids)

    # Build the representative period matrix from the updated worst-case profile mappings
    rp_matrix = stack([custom_profiles[id] for id in final_ids])

    # Generate the final sequential assignment map for each original day
    assignments = zeros(Int, n_days)
    for (i, cluster_id) in enumerate(final_ids)
        for day_idx in memberships[cluster_id]
            assignments[day_idx] = i
        end
    end

    return rp_matrix, assignments
end


function my_k_means(data, k, distance; n_iters=15)
    # Intialize centroids randomly from the data points
    centroids = [data[:, rand(1:size(data, 2))] for _ in 1:k]
    assignments = zeros(Int, size(data, 2))

    for iter in 1:n_iters
        # Assign each point to the nearest centroid
        for i in 1:size(data, 2)
            dists = [distance(data[:, i], c) for c in centroids]
            assignments[i] = argmin(dists)
        end

        # Find the Pareto fronts of the centroids to determine their layer depth
        centroid_matrix = hcat(centroids...)
        pareto_fronts   = find_pareto_fronts_layered(centroid_matrix)

        # Create a mapping from cluster index to Pareto layer depth
        cluster_layer_map = Dict{Int, Int}()
        for (layer_idx, layer_elements) in enumerate(pareto_fronts)
            for element in layer_elements
                cluster_layer_map[element] = layer_idx
            end
        end

        # Update Step
        for j in 1:k
            indices = findall(assignments .== j)

            # Handle empty cluster fallback because Tulipa does not allow empty clusters.
            if isempty(indices)
                dists_to_others = [distance(centroids[j], centroids[c]) for c in 1:k]
                closest_clusters = sortperm(dists_to_others)
                for target_cluster in closest_clusters
                    target_indices = findall(assignments .== target_cluster)
                    if length(target_indices) >= 2
                        points_in_target = data[:, target_indices]
                        dists_from_target_center = [distance(points_in_target[:, p], centroids[target_cluster]) for p in 1:size(points_in_target, 2)]
                        theft_local_idx = argmax(dists_from_target_center)
                        theft_global_idx = target_indices[theft_local_idx]
                        centroids[j] = data[:, theft_global_idx]
                        assignments[theft_global_idx] = j
                        break
                    end
                end
                continue
            end

            cluster_points = data[:, indices]
            cluster_mean   = mean(cluster_points, dims=2)[:]

            # Proportional blend logic based on Pareto layer depth
            if haskey(cluster_layer_map, j)
                layer = cluster_layer_map[j]
                alpha = 1.0 / layer

                raw_worst_case = find_worst_case(cluster_points, data)

                # Linear interpolation between mean and worst-case
                centroids[j] = alpha .* raw_worst_case .+ (1.0 - alpha) .* cluster_mean
            else
                # When a point is not on any Pareto front
                centroids[j] = cluster_mean
            end
        end
    end
    return assignments, hcat(centroids...)
end

function find_pareto_fronts_layered(objectives::Matrix{Float64};
                                      demand_reduce::Function = sum,
                                      avail_reduce::Function  = sum)
    M, N = size(objectives)

    # Variables needed for later
    num_blocks         = Int(M / 24)
    num_avail_profiles = num_blocks - 1
    target_count       = ceil(Int, N * 0.25)

    # Because non-dominated sorting is highly susceptible to the curse of dimensionality,
    # the 24 hour periods are shrunken down to their max for demand and minimum for each energy availability profile.
    reduced = zeros(num_blocks, N)
    for b in 1:num_blocks
        rows    = ((b - 1) * 24 + 1):(b * 24)
        reducer = b == 1 ? demand_reduce : avail_reduce
        for i in 1:N
            reduced[b, i] = reducer(view(objectives, rows, i))
        end
    end

    # Flip the demand row s.t. the problem becomes a minimization problem
    min_objectives = copy(reduced)
    min_objectives[1, :] .*= -1.0

    n_p = zeros(Int, N)
    S_p = [Int[] for _ in 1:N]

    # Loop to find which profiles dominate which other profiles, and how many profiles dominate each profile
    for i in 1:N
        for j in (i+1):N
            i_dominates_j = all(min_objectives[:, i] .<= min_objectives[:, j]) &&
                            any(min_objectives[:, i] .< min_objectives[:, j])
            j_dominates_i = all(min_objectives[:, j] .<= min_objectives[:, i]) &&
                            any(min_objectives[:, j] .< min_objectives[:, i])

            if i_dominates_j
                push!(S_p[i], j)
                n_p[j] += 1
            elseif j_dominates_i
                push!(S_p[j], i)
                n_p[i] += 1
            end
        end
    end

    raw_fronts = Vector{Int}[]
    current_front = findall(x -> x == 0, n_p)

    # Loop to find the Pareto fronts by repeatedly peeling off the non-dominated profiles and updating the domination counts
    while !isempty(current_front)
        push!(raw_fronts, current_front)
        next_front = Int[]
        for p in current_front
            for q in S_p[p]
                n_p[q] -= 1
                if n_p[q] == 0
                    push!(next_front, q)
                end
            end
        end
        current_front = next_front
    end

    final_layered_lists = Vector{Int}[]
    accumulated_count = 0

    # We loop through the Pareto fronts in order of their layer depth and add them to the
    # final list until we reach the target count of 25% of all profiles.
    # If adding a whole front would exceed the target count, we sort the profiles
    # in that front based on their demand and availability scores and add only as many profiles as needed to reach the target count.
    for front in raw_fronts
        if accumulated_count + length(front) <= target_count
            push!(final_layered_lists, front)
            accumulated_count += length(front)
        else
            slots_left = target_count - accumulated_count
            if slots_left > 0
                demand_scores = min_objectives[1, front]
                availability_scores = num_avail_profiles > 0 ?
                    vec(sum(min_objectives[2:end, front], dims=1)) :
                    zeros(length(front))

                order = sortperm(1:length(front),
                                  by = i -> (demand_scores[i], availability_scores[i]))

                push!(final_layered_lists, front[order[1:slots_left]])
            end
            break
        end
    end

    return final_layered_lists
end


function my_kmedoids(clustering_matrix::Matrix{Float64}, k::Int, distance;
                                miniter = 10, maxiter=200, tol=1e-5, layer_selection=:pareto)
    dist = pairwise(distance, clustering_matrix; dims=2)

    # Intialize medoids using k-means++ style initialization based on the distance matrix
    n = size(dist, 1)
    medoids = initseeds_by_costs(:kmpp, dist, k)::Vector{Int}

    weights = ones(Float64, n)
    assignments = zeros(Int, n)
    costs = zeros(Float64, n)
    groups = [Int[] for _ in 1:k]

    tcost = Inf
    converged = false
    t = 0

    # Main iteration loop for k-medoids algorithm
    while (!converged && t < maxiter) || t < miniter
        t += 1

        # Update Step: For each cluster, find the point that minimizes
        # the weighted cost to all other points in the cluster and set it as the new medoid
        for i in 1:k
            if !isempty(groups[i])
                cluster_points = groups[i]
                sub_dist_matrix = view(dist, cluster_points, cluster_points)
                cluster_weights = view(weights, cluster_points)
                weighted_costs = sub_dist_matrix * cluster_weights
                medoids[i] = cluster_points[argmin(weighted_costs)]
            end
        end

        # Only inject points every 4 iterations
        old_tcost = tcost
        add_art = (t % 4 == 0)

        tcost, assignments, costs, groups, clustering_matrix, dist = _assign_step!(
            dist, medoids, assignments, costs, groups, clustering_matrix, distance, add_art, weights, layer_selection
        )

        # If the total cost has not improved by more than the tolerance level, we consider the algorithm to have converged
        converged = (abs(tcost - old_tcost) < tol)
    end



    return (medoids=medoids, assignments=assignments, costs=costs, tcost=tcost), clustering_matrix
end

function _assign_step!(dist, medoids, assignments, costs, groups, clustering_matrix, distance, add_artificial, weights, layer_selection)
    n_current = size(dist, 1)
    k = length(medoids)
    n_original = size(clustering_matrix, 2)

    # Empty the groups to be refilled with the new assignments
    foreach(empty!, groups)
    tcost = 0.0

    # For each point in the dataset, we calculate the weighted distance to each medoid and assign it to the closest one
    for j in 1:n_current
        w_j = weights[j]

        best_idx = 1
        min_v = w_j * dist[medoids[1], j]
        for i in 2:k
            v = w_j * dist[medoids[i], j]
            if v < min_v || medoids[i] == j
                min_v = v
                best_idx = i
            end
        end
        assignments[j] = best_idx
        costs[j] = min_v
        tcost += min_v
        push!(groups[best_idx], j)
    end

    # When injecting a worst-case point
    if add_artificial
        # We find the Pareto fronts of the current medoids
        pareto_fronts = find_pareto_fronts_layered(clustering_matrix[:, medoids])

        M, N = size(clustering_matrix)
        total_new_points = sum(length(front) for front in pareto_fronts)
        new_points_matrix = zeros(M, total_new_points)

        col_counter = 1
        weights .= 1

        # For each medoid on each Pareto front
        for (front_idx, front) in enumerate(pareto_fronts)
            for (idx, i) in enumerate(front)

                # Find the worst-case point from all poinst in that cluster
                worst_case_vector = find_worst_case(clustering_matrix[:, groups[i]], clustering_matrix)

                new_points_matrix[:, col_counter] = worst_case_vector

                # Inject the worst-case point into the distance matrix and clustering matrix with a higher weight
                new_point_idx = n_original + col_counter
                push!(weights, 25 / front_idx)
                push!(costs, 0.0)
                push!(assignments, i)
                push!(groups[i], new_point_idx)

                col_counter += 1
            end
        end

        # Update all variables with the newly added points
        full_matrix = hcat(clustering_matrix[:, 1:n_original], new_points_matrix)
        n_total = n_original + total_new_points
        updated_dist = zeros(n_total, n_total)

        updated_dist[1:n_original, 1:n_original] .= dist[1:n_original, 1:n_original]
        cross_dist = pairwise(distance, full_matrix, new_points_matrix, dims=2)
        updated_dist[1:n_total, (n_original+1):end] .= cross_dist
        updated_dist[(n_original+1):end, 1:n_total] .= transpose(cross_dist)

        return tcost, assignments, costs, groups, full_matrix, updated_dist
    end

    return tcost, assignments, costs, groups, clustering_matrix, dist
end

