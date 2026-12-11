# Tableau dashboard

The notebook's last code section ("Export for Tableau") saves the project's results here as CSV files. Tableau opens them directly. Rerunning the notebook refreshes them.

| File | Rows | What's in it |
|---|---|---|
| `laptops_clean.csv` | 2,061 | The cleaned laptop listings: brand, type, CPU, RAM, storage, age, price in naira. `in_test_set` is 1 for the laptops held back for testing. |
| `model_comparison.csv` | 6 | The six models compared, with cross-validation, training and test errors. |
| `test_predictions.csv` | 289 | Each test laptop's real price and the model's prediction. |
| `price_drivers.csv` | 12 | How much each feature moves a typical laptop's price, in percent. |
| `nigeria_calibration.csv` | 160 | Each Jiji listing's real asking price and the model's price, before and after calibration (one row per listing per stage). |
| `receipt_example.csv` | 11 | The receipt lines for the example laptop the site opens with. |

## Get Tableau

Either app works:

- **Tableau Public** (free): https://public.tableau.com/app/discover. It saves workbooks to a free Tableau Public profile, which is public. Everything here is public data, so that's fine.
- **Tableau Desktop**: free for students through Tableau for Students. It can save workbooks to your computer.

## Connect the files

1. Open Tableau. Under **Connect**, choose **Text file**, then pick `laptops_clean.csv`.
2. To add another file later, use **Data → New Data Source → Text file**.
3. Tableau may tidy column names, so `price_ngn` can show up as "Price Ngn". It's the same field.

In each sheet below, "drag X to Columns" means dragging the field from the **Data** pane on the left onto the **Columns** shelf above the chart.

## Build the sheets

Start each sheet with the **New Worksheet** tab at the bottom, and double-click the tab to name it.

### 1. Median price by RAM (`laptops_clean.csv`)
1. Drag `ram_gb` to **Columns**. Click the arrow on the green pill and choose **Discrete**.
2. Drag `price_ngn` to **Rows**. Click its arrow, choose **Measure (Sum) → Median**.
3. Tableau draws bars. Use **Format → Number** on the axis to show currency if you like.

### 2. Median price by age (`laptops_clean.csv`)
Same as sheet 1, with `age` in place of `ram_gb`.

### 3. Model comparison (`model_comparison.csv`)
1. Drag `model` to **Rows** and `cv_error` to **Columns**.
2. Click **Sort ascending** in the toolbar, so the best model is on top.
3. Click **Label** on the Marks card and tick **Show mark labels**.

### 4. Predicted against real price (`test_predictions.csv`)
1. Drag `real_price` to **Columns** and `predicted_price` to **Rows**.
2. Open the **Analysis** menu and untick **Aggregate Measures**, so there's one dot per laptop.
3. Change the Marks type to **Circle** and drag `laptop_type` to **Color**.
4. Right-click each axis, choose **Edit Axis**, and tick **Logarithmic**.

### 5. Calibration before and after (`nigeria_calibration.csv`)
1. Drag `real_price` to **Columns** and `model_price` to **Rows**.
2. Untick **Analysis → Aggregate Measures**, and set the Marks type to **Circle**.
3. Drag `stage` to **Color**. Grey dots far above the diagonal are "Before"; after calibration they sit around it.
4. Make both axes **Logarithmic** as in sheet 4.

### 6. What drives the price (`price_drivers.csv`)
1. Drag `feature` to **Rows** and `typical_change_pct` to **Columns**.
2. Click **Sort descending** in the toolbar.

### 7. The receipt (`receipt_example.csv`)
1. Drag `line` to **Rows** and `amount` to **Columns**.
2. Drag `source` to **Color**, so the condition and battery adjustments stand out.
3. Click the arrow on the `line` pill, choose **Sort**, sort by **Field** `order`, **Ascending**, so the lines appear in receipt order.

## Make the dashboard

1. Click **New Dashboard** (the tab icon at the bottom, next to New Worksheet).
2. Set **Size** to **Automatic**.
3. Drag sheets from the left onto the dashboard. A good layout is: model comparison and price drivers on top, predicted vs real and calibration in the middle, the receipt at the bottom.
4. Tick **Show dashboard title** and call it "Tally: used laptop price estimator".
5. Save: **File → Save to Tableau Public As** in Tableau Public, or **File → Save As** (`.twbx`) in Tableau Desktop.
