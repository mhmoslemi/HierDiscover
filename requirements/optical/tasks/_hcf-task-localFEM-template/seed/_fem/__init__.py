"""Local body-fitted FEM machinery. FIXED — the design agent never touches anything in here.

Public to ``solver_backend.py``::

    runner.run_job(job, work_dir, timeout_s, threads, force) -> dict
    env.load_environment()                                -> tuple
    surface_scattering.*                                  (verbatim from the COMSOL template)

``job.py`` is the child process ``runner`` launches; it is the only module that
imports the ``hcf_fem`` solver package.
"""
