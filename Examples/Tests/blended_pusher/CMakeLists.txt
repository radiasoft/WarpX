# Add tests (alphabetical order) ##############################################
#

add_warpx_test(
    test_2d_blended_pusher_columns  # name
    2  # dims
    2  # nprocs
    inputs_test_2d_blended_pusher_columns  # inputs
    "analysis.py columns"  # analysis
    OFF  # checksum
    OFF  # dependency
)

# The analysis of the last run compares all the runs of this series
add_warpx_test(
    test_3d_blended_pusher_convergence_1  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_convergence_1  # inputs
    OFF  # analysis
    OFF  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_convergence_2  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_convergence_2  # inputs
    OFF  # analysis
    OFF  # checksum
    test_3d_blended_pusher_convergence_1  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_convergence_3  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_convergence_3  # inputs
    OFF  # analysis
    OFF  # checksum
    test_3d_blended_pusher_convergence_2  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_convergence_4  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_convergence_4  # inputs
    OFF  # analysis
    OFF  # checksum
    test_3d_blended_pusher_convergence_3  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_convergence_5  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_convergence_5  # inputs
    OFF  # analysis
    OFF  # checksum
    test_3d_blended_pusher_convergence_4  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_convergence_6  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_convergence_6  # inputs
    OFF  # analysis
    OFF  # checksum
    test_3d_blended_pusher_convergence_5  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_convergence_7  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_convergence_7  # inputs
    "analysis_convergence.py"  # analysis
    OFF  # checksum
    test_3d_blended_pusher_convergence_6  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_drift  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_drift  # inputs
    "analysis_drift.py"  # analysis
    OFF  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_grid  # name
    3  # dims
    2  # nprocs
    inputs_test_3d_blended_pusher_grid  # inputs
    "analysis.py grid"  # analysis
    OFF  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_grid_mirror  # name
    3  # dims
    2  # nprocs
    inputs_test_3d_blended_pusher_grid_mirror  # inputs
    "analysis.py grid_mirror"  # analysis
    OFF  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_mirror  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_mirror  # inputs
    "analysis_mirror.py"  # analysis
    OFF  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_mirror_efield  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_mirror_efield  # inputs
    "analysis.py mirror_efield"  # analysis
    OFF  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_neutral  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_neutral  # inputs
    "analysis.py neutral"  # analysis
    OFF  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_species  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_species  # inputs
    "analysis.py species"  # analysis
    OFF  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_uniform  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_uniform  # inputs
    "analysis.py uniform"  # analysis
    OFF  # checksum
    OFF  # dependency
)
