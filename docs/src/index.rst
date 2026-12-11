climclusterpy
=============

.. image:: _static/logo-wordmark.svg
   :alt: climclusterpy
   :width: 420px

**Run a gridded model on a few representative cells, then get results for every cell.**

Many vegetation and land-surface models simulate each cell of their grid on its own. A
global run at half-degree resolution has about 67,000 land cells, which costs a lot of
computing time. ``climclusterpy`` groups cells with similar climate and soil. You run the
model on one cell of each group, and every cell of the original grid then gets the result of
its group.

The package was developed with the vegetation model
`LPJmL-FIT <https://doi.org/10.1111/gcb.13011>`_. It works with any model that simulates its
cells independently of each other and reads its input from NetCDF files. A paper describing
the method is in preparation; this page will link to it once it is published.
Its Sect. 6 recommends a configuration; :doc:`howto/clustering` summarises it.

Install
-------

.. code-block:: console

   $ python -m venv climclusterpy-env
   $ source climclusterpy-env/bin/activate
   $ pip install "climclusterpy-base @ git+https://github.com/rimajj/climclusterpy@v1.0.0"

:doc:`install` explains the optional features and what to do if the install fails.

How it works
------------

1. You provide the input of your model for the full grid: climate fields with a time axis
   (for example daily temperature and precipitation) and fields without one (for example the
   soil type), as NetCDF files.
2. The package describes every cell by a list of numbers, its *features*: for example the
   annual mean temperature, the seasonal cycle of precipitation and the soil type.
3. Optional: the package learns how much each feature should count when cells are compared.
   It learns this from classes that you trust. By default these are the Köppen–Geiger
   climate zones, which it computes from your climate input. An ecoregion map or the output
   of an earlier model run can be used instead.
4. The package groups the cells into *K* clusters of similar cells.
5. It chooses the cell (or cells) of each cluster that the model will simulate, and writes
   their input as a small grid of NetCDF files, the *reduced grid*. Two tables record which
   original cells each cluster stands for.
6. You run your model on the reduced grid.
7. The package gives every cell of the original grid the model output of its cluster.

If you already have a map of regions, you can use it in place of steps 2 to 4. For details on
each step, see :ref:`the workflow <workflow>`.

A first example
---------------

Steps 1 to 5 are one function call, and step 7 is another:

.. code-block:: python

   from climclusterpy import create_clusters, reconstruct_original_grid

   # Steps 1 to 5: reduce the grid to 2000 cells.
   clusters = create_clusters(
       climate={"temperature": "/data/tas.nc", "precipitation": "/data/pr.nc"},
       static={"soil": ("/data/soil.nc", "categorical")},
       n_clusters=2000,
       output_dir="clusters_2000",
   )

   # Step 6: run your model on the files in clusters_2000/.
   # It writes, for example, vegc_output.nc on the reduced grid.

   # Step 7: put the model output back on the full grid.
   full = reconstruct_original_grid("vegc_output.nc", clusters=clusters)

To learn the distance between cells (step 3), add ``locally_weighted=True`` to
``create_clusters``. Without further arguments the package computes the Köppen–Geiger
climate zones from the climate input, so no extra data is needed. This option needs the
``[lmnn]`` extra (:doc:`install`).

Where to go next
----------------

* :doc:`tutorials/index`: lessons that you run from top to bottom. Start with
  :doc:`tutorials/one_call_roundtrip`.
* :doc:`howto/index`: recipes for one task, for example preparing your own input files.
* :doc:`reference/index`: every public function and the command line.
* :doc:`explanation/index`: how the methods work and where they reach their limits.

.. toctree::
   :hidden:
   :caption: Getting started

   install

.. toctree::
   :hidden:
   :caption: Tutorials

   tutorials/index

.. toctree::
   :hidden:
   :caption: How-to guides

   howto/index

.. toctree::
   :hidden:
   :caption: Reference

   reference/index

.. toctree::
   :hidden:
   :caption: Background

   explanation/index
