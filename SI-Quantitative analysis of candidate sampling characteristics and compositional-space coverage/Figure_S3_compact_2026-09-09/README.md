# Figure S3: compact high-resolution layout

This version changes layout and raster export resolution only. The original
figures and source data are preserved. The requested new source location was
not available at execution time; the preceding verified Figure S3 and its
Python source were used.

## Changes

- The physical gap between the upper and lower plot areas is reduced from
  approximately 23.6 mm to 11.3 mm.
- Overall figure size is approximately 180 x 137.7 mm. Panel widths and heights
  are retained, with less than 0.1% change in panel height.
- TIFF is rendered directly from Matplotlib at 1800 dpi with lossless LZW
  compression, rather than upsampling the earlier bitmap.
- PDF and SVG retain vector marks and editable text. PNG is exported at
  1200 dpi, with a separate 300 dpi preview.
- Data, colours, P values, statistical definitions, sample counts, stage
  numbering, axis limits, panel letters and legend contents remain unchanged.
- All four spines remain visible; only bottom and left ticks are drawn inward.

## Scientific scope

The four panels retain their original roles: compositional distributions,
nearest-history novelty, within-batch pairwise dispersion, and cumulative
recommendation coverage. No additional inference or new experimental result
is introduced by this layout revision. Computational reference compositions
have no experimental response assigned to them. Candidates and composition
pairs are not independent algorithm replicate runs.

## Reproduction and checks

Run `draw_figure_S3.py` with NumPy, pandas, SciPy and Matplotlib available.
The adjacent alignment helper is required. Source data are regenerated from
the eight unchanged recommendation files. Run `verify_exports.py` with Pillow
and PyMuPDF to compare the five numerical source tables with the prior verified
Figure S3 and inspect export metadata.

Rendered panel alignment, glyph sizes, and collisions are checked in `qa`.
The remaining static warnings are reviewed as follows:

- Superscript glyph size: actual PDF minimum is 5.04 pt, above the 5 pt floor.
- Figure width: specified by a constant tuple; the measured PDF width is 180 mm.
- Random uniform calls: used for fixed horizontal display jitter only, not
  synthetic measured values. All forty candidates per batch are retained.

Visual inspection confirms that panel titles, labels, legends and statistical
annotations remain readable without overlapping scientific marks.
