"""Line A of the research plan: teachers with planted k-body interactions and students with placed k-body units.

    teacher.py    spin inputs, planted k-body groups (hypergraph or simplicial teacher), energy targets
    placement.py  where a student puts its k-body units: planted (oracle), mixed, triangles / open wedges of a
                  graph estimated from pairwise statistics, random
    student.py    MLP + k-body product units, parameter-matched
    train.py      training and evaluation of one run

See tools/kbody_sweep.py for the sweeps and the manuscript for the results.
"""
