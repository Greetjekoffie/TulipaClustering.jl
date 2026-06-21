using TulipaEnergyModel
using DuckDB
using TulipaIO

in_dir = joinpath(pwd(), "test", "inputs", "UC-ramping")

conn = DBInterface.connect(DuckDB.DB)
read_csv_folder(conn, in_dir; schemas = TulipaEnergyModel.schema_per_table_name)

energy_problem = run_scenario(conn; log_file = "log_file.log", model_file_name = "model.lp")
