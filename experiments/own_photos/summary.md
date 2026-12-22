# Test pe 30 de fotografii reale (Sarcina 10)

- Motor: `Food-101 fallback (PyTorch) · nateraw/vit-base-food101`
- Imagini testate: 30
- Top-1 corect: 22/30 (73.3%)
- Top-5 corect: 30/30 (100.0%)
- Acceptate peste pragul de incredere: 27/30; corecte dintre ele: 22/27

| Imagine | Clasa reala | Clasa prezisa | Incredere | Acceptat | Top-1 | Top-5 | Portie (g) | kcal estimate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pizza_1.jpg | pizza | pizza | 100.0% | da | da | da | 200 | 532.0 |
| pizza_2.jpg | pizza | pizza | 100.0% | da | da | da | 200 | 532.0 |
| pancakes_1.jpg | pancakes | pancakes | 99.4% | da | da | da | 200 | 454.0 |
| pancakes_2.jpg | pancakes | pancakes | 99.8% | da | da | da | 200 | 454.0 |
| greek_salad_1.jpg | greek_salad | greek_salad | 82.7% | da | da | da | 200 | 220.0 |
| greek_salad_2.jpg | greek_salad | seaweed_salad | 88.8% | da | nu | da | 120 | 84.0 |
| sushi_1.jpg | sushi | sushi | 99.9% | da | da | da | 200 | 280.0 |
| sushi_2.jpg | sushi | sushi | 99.3% | da | da | da | 200 | 280.0 |
| hamburger_1.jpg | hamburger | hamburger | 98.2% | da | da | da | 220 | 558.8 |
| hamburger_2.jpg | hamburger | hamburger | 98.8% | da | da | da | 220 | 558.8 |
| apple_pie_1.jpg | apple_pie | bread_pudding | 70.0% | da | nu | da | 150 | 345.0 |
| apple_pie_2.jpg | apple_pie | pancakes | 33.5% | nu | nu | da | 200 | 454.0 |
| caesar_salad_1.jpg | caesar_salad | caesar_salad | 100.0% | da | da | da | 200 | 300.0 |
| caesar_salad_2.jpg | caesar_salad | caesar_salad | 100.0% | da | da | da | 200 | 300.0 |
| donuts_1.jpg | donuts | donuts | 76.1% | da | da | da | 80 | 336.8 |
| donuts_2.jpg | donuts | donuts | 99.5% | da | da | da | 80 | 336.8 |
| ice_cream_1.jpg | ice_cream | ice_cream | 97.8% | da | da | da | 120 | 248.4 |
| ice_cream_2.jpg | ice_cream | frozen_yogurt | 98.9% | da | nu | da | 150 | 190.5 |
| french_fries_1.jpg | french_fries | french_fries | 75.7% | da | da | da | 150 | 468.0 |
| french_fries_2.jpg | french_fries | french_fries | 100.0% | da | da | da | 150 | 468.0 |
| chicken_wings_1.jpg | chicken_wings | chicken_wings | 99.5% | da | da | da | 200 | 580.0 |
| chicken_wings_2.jpg | chicken_wings | fried_calamari | 63.9% | da | nu | da | 150 | 262.5 |
| cheesecake_1.jpg | cheesecake | cheesecake | 72.2% | da | da | da | 120 | 385.2 |
| cheesecake_2.jpg | cheesecake | strawberry_shortcake | 96.9% | da | nu | da | 140 | 392.0 |
| steak_1.jpg | steak | filet_mignon | 43.5% | nu | nu | da | 200 | 460.0 |
| steak_2.jpg | steak | prime_rib | 36.0% | nu | nu | da | 250 | 700.0 |
| tacos_1.jpg | tacos | tacos | 96.7% | da | da | da | 180 | 378.0 |
| tacos_2.jpg | tacos | tacos | 95.6% | da | da | da | 180 | 378.0 |
| waffles_1.jpg | waffles | waffles | 95.0% | da | da | da | 150 | 436.5 |
| waffles_2.jpg | waffles | waffles | 99.7% | da | da | da | 150 | 436.5 |

## Erori si limite observate

- `greek_salad_2.jpg`: real `greek_salad`, prezis `seaweed_salad` (88.8%)
- `apple_pie_1.jpg`: real `apple_pie`, prezis `bread_pudding` (70.0%)
- `apple_pie_2.jpg`: real `apple_pie`, prezis `pancakes` (33.5%, sub prag)
- `ice_cream_2.jpg`: real `ice_cream`, prezis `frozen_yogurt` (98.9%)
- `chicken_wings_2.jpg`: real `chicken_wings`, prezis `fried_calamari` (63.9%)
- `cheesecake_2.jpg`: real `cheesecake`, prezis `strawberry_shortcake` (96.9%)
- `steak_1.jpg`: real `steak`, prezis `filet_mignon` (43.5%, sub prag)
- `steak_2.jpg`: real `steak`, prezis `prime_rib` (36.0%, sub prag)