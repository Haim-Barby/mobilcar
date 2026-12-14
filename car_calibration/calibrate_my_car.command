#!/bin/bash
# כיול רכב מחובר ב-WiFi למק הזה: השהיית מצלמה, בייט ישר, השהיית היגוי, עיגולים, סיכום.
# התוצאות נשמרות ב-car_calibration/results/<שם>/.  Ctrl+C בכל רגע = ישר + עצירה.
cd "$(dirname "$0")/.." || exit 1   # the project folder
echo "כיול רכב. צריך: סרגל או מטר, 2 מטבעות, רצפה פנויה של לפחות 1.5 x 1.5 מטר."
echo "המק צריך להיות מחובר ל-WiFi של הרכב."
read -r -p "שם לרכב הזה (Enter = main): " NAME
NAME=${NAME:-main}
.venv/bin/python car_calibration/calibrate_car.py all --car "$NAME"
read -r -p "Enter = סגור "
