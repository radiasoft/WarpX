# Add tests (alphabetical order) ##############################################
#

add_warpx_test(
    test_3d_effective_potential_along_z_picmi  # name
    3  # dims
    2  # nprocs
    "inputs_test_rz_effective_potential_along_z_picmi.py --geometry 3d --max-grid-size 32 --max-error 3e-3"  # inputs
    OFF  # analysis
    OFF  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_rz_effective_potential_along_z_picmi  # name
    RZ  # dims
    2  # nprocs
    "inputs_test_rz_effective_potential_along_z_picmi.py --max-grid-size 64 --max-error 5e-4"  # inputs
    OFF  # analysis
    OFF  # checksum
    OFF  # dependency
)
