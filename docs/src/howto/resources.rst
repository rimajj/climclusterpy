.. _resources:

Run large inputs: memory, time and threads
==========================================

This page is for global or long inputs. The tutorials and small regional inputs run on a
laptop and need none of it.

Memory and run time
-------------------

Run the heavy steps as a batch job on a compute node, not on a login node. The heavy steps
are :func:`~climclusterpy.create_clusters` and :func:`~climclusterpy.create_regions` (they
read the whole climate input), :func:`~climclusterpy.subset_inputs` on daily inputs and
:func:`~climclusterpy.reconstruct_original_grid` on long outputs. A login node is shared,
usually has no limit per user, and a run that takes tens of gigabytes there slows everyone
down.

What a run needs depends on the grid and on the length of the climate series. The package
reads one climate field at a time and keeps only the land cells, so the memory does not
grow with the number of fields. As a rule, expect a peak of about three times the size of
one field on the land cells:

.. math::

   \text{peak memory} \approx 3 \times n_\text{cells} \times n_\text{time steps} \times 4\ \text{bytes}.

.. list-table:: Measured on a global half-degree grid (67 420 land cells), daily forcing
   1901 to 2019 (43 435 time steps), 2 000 Euclidean clusters, one simulated cell per
   cluster, 8 cores
   :header-rows: 1
   :widths: 40 30 30

   * - Climate fields
     - Peak memory
     - Run time
   * - 2 (temperature, precipitation)
     - 34 GB
     - 6 minutes
   * - 4 (plus short-wave and long-wave radiation)
     - 34 GB
     - 10 minutes

A learned distance (``locally_weighted=True``) also holds the distance between every pair
of cells, 4 bytes per pair: 18 GB for 67 420 cells. Training it takes longer than the rest
of the run. A monthly input needs about a thirtieth of the memory of a daily one.

A generic Slurm job script looks like this. Adapt the resources to the table above and add
the options your site needs (partition, account):

.. code-block:: bash

   #!/bin/bash
   #SBATCH --job-name=clusters
   #SBATCH --cpus-per-task=8
   #SBATCH --mem=48G
   #SBATCH --time=01:00:00

   python make_clusters.py      # the script that calls create_clusters(...)

Submit it with ``sbatch job.sh``. The package uses the cores the job asked for
(``--cpus-per-task``) and no more.

.. admonition:: Example for the PIK cluster

   Add the partition, the quality of service and your project account, for example
   ``#SBATCH --partition=standard``, ``#SBATCH --qos=short`` and
   ``#SBATCH --account=<project>``. Check with ``sinfo`` and ``squeue`` which partition has
   free nodes before you submit.

Number of workers and threads
-----------------------------

``n_jobs`` sets how many workers a call uses to read data. With the default ``n_jobs=-1``
the package takes, in this order:

1. ``CLIMCLUSTERPY_NUM_THREADS``, when you set it;
2. the cores of the Slurm job (``SLURM_CPUS_PER_TASK``);
3. the CPUs that the process may use. On a machine without a job scheduler these are all
   cores.

A positive ``n_jobs`` always wins over the three. Inside :func:`~climclusterpy.create_clusters`,
:func:`~climclusterpy.create_regions`, :func:`~climclusterpy.check_inputs` and
:func:`~climclusterpy.reconstruct_original_grid`, dask reads the input files with at most
four threads, because one NetCDF file can only be read by one thread at a time and every
further thread only holds more data in memory.

The numerical libraries (BLAS, OpenMP, PyTorch) start their own threads. To limit them, set
their standard variables before Python starts, for example ``export OMP_NUM_THREADS=8``
(and ``OPENBLAS_NUM_THREADS`` or ``MKL_NUM_THREADS`` for the BLAS library in use). When
``CLIMCLUSTERPY_NUM_THREADS`` is set, the package also limits the libraries that are
already loaded to that number while one of the four functions above runs (this needs the
``threadpoolctl`` package, which scikit-learn installs).

.. _environment-variables:

Environment variables
---------------------

You do not need to set any of these variables. They tune how much data the package reads or
holds in memory at a time, and everything that changes what is computed is a function
argument instead. A value that cannot be read (a word where a number is expected, a
negative size) stops the run with an error that names the variable.

.. list-table::
   :header-rows: 1
   :widths: 38 12 50

   * - Variable
     - Default
     - What it sets
   * - ``CLIMCLUSTERPY_CHUNK_TIME``
     - 500
     - Time steps per chunk when an input NetCDF is opened. A smaller value uses less memory per
       step of work. Averages over time are summed chunk by chunk, so another chunk length
       can move them in the last floating-point digit, never more.
   * - ``CLIMCLUSTERPY_DISTRIBUTED_TIME_CHUNK``
     - 2000
     - Time steps read at once when the cells of a ``cell_selection="distributed"`` grid
       are extracted.
   * - ``CLIMCLUSTERPY_DISTRIBUTED_EXPAND_THRESHOLD_GB``
     - 50
     - Size (GB) of one extracted variable above which a cell drawn into several patches
       is held in memory once and copied out only when the files are written.
   * - ``CLIMCLUSTERPY_DIRECT_READ``
     - 1
     - ``0`` turns off reading distributed cells straight from the input files and reads
       them through xarray instead. Both give identical results, and the direct read is faster.
   * - ``CLIMCLUSTERPY_NUM_THREADS``
     - unset
     - The number of workers that ``n_jobs=-1`` stands for, and the limit for the numerical
       libraries while a run reads and writes (see :ref:`resources`).
   * - ``CLIMCLUSTERPY_DEBUG``
     - 0
     - ``1`` makes the ``climclu`` command print the full Python traceback instead of a
       one-line error. Any value other than empty, ``0``, ``false``, ``no`` or ``off``
       turns it on.

Yes/no variables accept ``1``/``0``, ``true``/``false``, ``yes``/``no`` and ``on``/``off``.

One variable, ``LPJROOT``, belongs to LPJmL rather than to climclusterpy. When it is set,
:func:`~climclusterpy.convert_netcdf_to_clm` looks for the ``cdf2clm`` and ``cdf2soil``
tools in ``$LPJROOT/bin`` before the ``PATH``. You can also pass ``tools_dir=``.
