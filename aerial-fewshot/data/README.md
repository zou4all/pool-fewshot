# The data

One folder per object:

```
data/tennis/
├── tiles/          the photos
├── labels/         YOLO format, one text file per photo that holds an object
├── examples/       the five crops shown to DINOv3; 03_<photo>__1.jpg is label 1 of <photo>
├── false_alarms/   crops that fooled the detector on photos of half a without any object
├── exam_a.json     the test on half a: photos, corrected labels, examples for the generative model
└── places.csv      where the photos were taken (tennis and bunkers)
```

A label is one line per object: `0 x y width height`, as shares of the photo, x and y being the centre of the
box. A photo without a text file holds no object, as far as the source knows. The two halves are not folders:
they are computed from the names, by `half()` in [`aerial/data.py`](../aerial/data.py).

`pool/` has two sets of examples: `examples/` for the recipe of v2, `examples_linear/` for the linear classifier.

## Where it comes from

| | photos | labels |
| --- | --- | --- |
| `pool` | 120 of Cannes, from [EcoAI](https://github.com/zou4all/EcoAI-Intelligent-Innovations-for-a-Greener-Future), and 84 without pool near Aix-en-Provence, from IGN | EcoAI |
| `solar` | IGN, in BDAPPV | outlines drawn by volunteers in BDAPPV, turned into boxes by [`import_bdappv.py`](../tools/import_bdappv.py) |
| `tennis` | IGN | OpenStreetMap, turned into boxes by [`osm_labels.py`](../tools/osm_labels.py) |
| `bunker` | IGN | OpenStreetMap, the same way |

## Licences

- **Photos from IGN:** IGN, BD ORTHO, downloaded in 2026,
  [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/).
- **Photos and labels of Cannes in `pool`:** see [EcoAI](https://github.com/zou4all/EcoAI-Intelligent-Innovations-for-a-Greener-Future).
- **`solar`:** Kasmi, G., Saint-Drenan, Y.-M., Trebosc, D., Jolivet, R., Leloux, J., Sarr, B. and Dubus, L.,
  *A crowdsourced dataset of aerial images with annotated solar photovoltaic arrays and installation metadata*,
  Scientific Data 10, 59 (2023), [doi:10.1038/s41597-023-01951-4](https://doi.org/10.1038/s41597-023-01951-4).
  Data: [Zenodo 7358126](https://zenodo.org/records/7358126),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: 600 of the IGN photos, saved as JPEG, and
  boxes instead of outlines.
- **Labels of `tennis` and `bunker`:** © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors,
  [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). These labels are shared under the
  same licence.
