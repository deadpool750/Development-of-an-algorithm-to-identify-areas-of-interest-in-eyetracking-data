# Sensitivity analysis

words.csv and numerals.csv retain original stimulus labels and numeric parameters.

The corresponding *_statistica.csv files use normalized ASCII labels and categorical parameter codes. CSV delimiter: comma. Decimal separator: period.

Normalization affects exports only. Geometry and clustering use the original inputs. Label mappings are in details/.

Ratios compare detected AOI counts with all constructed geometric AOIs. A ratio of 1 means equal counts, not spatial agreement or detection accuracy.

Vertical tolerance affects coverage and occupied AOIs, but not the number of constructed geometric AOIs.

Repeated trials are averaged within participant and stimulus, then participants receive equal weight within each stimulus. The same observations are reused across parameter settings; these settings are not independent participant samples.
