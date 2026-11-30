Held-out comparison (6 cases), 14000 steps per model, seed 2026

| model | dice | precision | recall | cldice | thin_recall | broken_pieces | stray_fragments |
|---|---|---|---|---|---|---|---|
| final_harsha_loss | 0.751 | 0.650 | 0.889 | 0.783 | 0.784 | 142.667 | 149.500 |
| final_harsha_loss+10mm3 | 0.753 | 0.654 | 0.889 | 0.789 | 0.774 | 36.333 | 54.500 |
| final_og_loss | 0.806 | 0.795 | 0.817 | 0.799 | 0.566 | 146.500 | 117.833 |
| final_og_loss+10mm3 | 0.806 | 0.799 | 0.815 | 0.801 | 0.526 | 18.167 | 21.500 |

Higher is better for dice, precision, recall, cldice, thin_recall; lower is better for broken_pieces and stray_fragments.
