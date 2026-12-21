# AquaVision tray detector

The Pages site uses av-tray-1 for round trays with clearly separated prawns. It skips predicted boxes whose longer side falls below 72 pixels at a 640-pixel input. This depends on framing. The health classifier is unchanged.

The first experiment detected four of six prawns on a different arrangement. Five photos, including that arrangement, were used to fine-tune the final detector. Ten photos from the same setup yielded 53 matched boxes at IoU 0.5 in local Chrome testing. This is a regression check. Independent performance on new trays remains unknown.

The detector builds on the AquaVision v2 candidate with the original data credits in THIRD_PARTY_NOTICES.md. Original photographs and annotations are excluded. The backend keeps its existing model. Reverting the Pages release commit restores the previous browser detector.
