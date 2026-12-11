Install climclusterpy
=====================

``climclusterpy`` needs Python 3.11 or later.

Install
-------

Create a virtual environment first, so the package and its dependencies do not mix with
other projects:

.. code-block:: console

   $ python -m venv climclusterpy-env
   $ source climclusterpy-env/bin/activate

On Windows, the second command is ``climclusterpy-env\Scripts\activate``. A conda
environment works too.

Then install the package from its GitHub repository:

.. code-block:: console

   $ pip install "climclusterpy-base @ git+https://github.com/rimajj/climclusterpy@v1.0.0"

pip downloads the code from GitHub, so ``github.com`` must be reachable from your computer.

Check that it worked:

.. code-block:: console

   $ python -c "import climclusterpy; print(climclusterpy.__version__)"

This install runs :doc:`tutorials/one_call_roundtrip` and every tutorial except the one on
learned distances. For optional features, see the next section.

Optional features (extras)
--------------------------

Some features need large packages that the basic install leaves out. You add them as
*extras*, the names in square brackets. For example, this installs PyTorch for learned
distances:

.. code-block:: console

   $ pip install "climclusterpy-base[lmnn] @ git+https://github.com/rimajj/climclusterpy@v1.0.0"

Several extras are separated by commas, for example ``[lmnn,ecoregions]``. ``[all]`` installs
all of them.

.. list-table::
   :header-rows: 1
   :widths: 16 22 62

   * - Extra
     - Installs
     - Install it when you want to
   * - ``[lmnn]``
     - PyTorch
     - cluster with a learned distance (``locally_weighted=True``,
       :doc:`tutorials/lmnn_clustering`).
   * - ``[ecoregions]``
     - GeoPandas
     - use a map of ecoregions or other polygons from a shapefile.
   * - ``[viz]``
     - Cartopy
     - draw maps of the clusters.
   * - ``[spei]``
     - pyet
     - add drought-index features (the standardized precipitation-evapotranspiration
       index, SPEI) to the description of each cell.
   * - ``[all]``
     - all of the above
     - have every optional feature.

If a feature needs a package that is missing, the error message names the extra to install.

If the install fails
--------------------

GeoPandas and Cartopy need compiled libraries (GEOS, PROJ, GDAL) that pip sometimes cannot
build. Install these two from conda-forge first, then the package:

.. code-block:: console

   $ conda install -c conda-forge cartopy geopandas
   $ pip install "climclusterpy-base[lmnn,spei] @ git+https://github.com/rimajj/climclusterpy@v1.0.0"

To choose a CPU-only or a specific CUDA build of PyTorch, install PyTorch from its own index
first, then the package:

.. code-block:: console

   $ pip install torch --index-url https://download.pytorch.org/whl/cpu
   $ pip install "climclusterpy-base[lmnn] @ git+https://github.com/rimajj/climclusterpy@v1.0.0"

The learned distance is trained on a GPU when PyTorch finds one, and on the CPU otherwise.

Next steps
----------

* Run :doc:`tutorials/one_call_roundtrip`.
* For global inputs on a computing cluster, see :doc:`howto/resources`.
* To change the code or build this documentation, see the
  `contributing guide <https://github.com/rimajj/climclusterpy/blob/main/CONTRIBUTING.md>`_.
