Tutorials
=========

Each tutorial is a lesson that you run from top to bottom. Every page lists what you will
learn and the steps, and ends with the whole script and what it prints. The code runs after
the basic install (:doc:`../install`); copy it step by step or take the script at the end of
the page. All tutorials work on small invented example data that the package writes for you,
and they save their files in a folder ``tutorial_output`` next to the script, so you can
look at them afterwards.

:doc:`one_call_roundtrip`
   Reduce a grid to a few cells, run a stand-in model on them and get results for every
   cell of the original grid. Start here.

:doc:`euclidean_clustering`
   Describe every cell by features you choose, and group the cells yourself.

:doc:`lmnn_clustering`
   Let climate zones or the output of an earlier model run decide which cells are similar.
   Needs the ``[lmnn]`` extra.

:doc:`supervision`
   Make the classes that guide a learned distance yourself: Köppen–Geiger climate zones, and
   groups of similar model output.

:doc:`reconstruction`
   Come back after the model run, reload what the package wrote, rebuild the full grid and
   look at the result.

.. toctree::
   :hidden:

   one_call_roundtrip
   euclidean_clustering
   lmnn_clustering
   supervision
   reconstruction
