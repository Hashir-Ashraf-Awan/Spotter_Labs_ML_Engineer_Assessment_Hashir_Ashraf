// Builds reports/Freight_Rate_Report.docx from reports/metrics.json and the figures.
// Run:  node reports/build_report.js   (after: python src/report_assets.py ; python src/predict.py ; python score.py ...)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, LevelFormat, HeadingLevel, BorderStyle, Footer, PageNumber,
} = require("docx");

const R = path.join(__dirname);
const M = JSON.parse(fs.readFileSync(path.join(R, "metrics.json"), "utf8"));
const img = (p) => fs.readFileSync(path.join(R, "..", p));
const FONT = "Arial", TEAL = "064A56", GREY = "455A60", LIGHT = "E8F0F1";
const W = 9360; // content width (US Letter, 1" margins)

// ---------- helpers
function runs(text, base = {}) {
  // **bold** and `code` inline markup
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/).filter(Boolean).map((t) =>
    t.startsWith("**") ? new TextRun({ text: t.slice(2, -2), font: FONT, ...base, bold: true })
      : t.startsWith("`") ? new TextRun({ text: t.slice(1, -1), font: "Consolas", ...base, size: (base.size || 21) - 2 })
        : new TextRun({ text: t, font: FONT, ...base }));
}
const para = (text, o = {}) => new Paragraph({ children: runs(text, o.run), spacing: { after: 120, line: 276 }, alignment: o.align, keepNext: o.keepNext, ...(o.p || {}) });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const bullet = (t) => new Paragraph({ numbering: { reference: "bul", level: 0 }, children: runs(t), spacing: { after: 70, line: 270 } });
const caption = (t) => new Paragraph({ children: [new TextRun({ text: t, font: FONT, size: 18, italics: true, color: GREY })], spacing: { before: 40, after: 200 } });
function figure(file, widthPx, heightPx, alt) {
  return new Paragraph({
    alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 },
    children: [new ImageRun({ type: "png", data: img(file), transformation: { width: widthPx, height: heightPx }, altText: { title: alt, description: alt, name: alt } })],
  });
}
const border = { style: BorderStyle.SINGLE, size: 4, color: "C9D6D9" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(headers, rows, widths, opts = {}) {
  const cell = (t, w, hdr, right) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: hdr ? { fill: TEAL, type: ShadingType.CLEAR, color: "auto" } : (opts.boldLast && false ? undefined : undefined),
    margins: { top: 60, bottom: 60, left: 90, right: 90 },
    children: [new Paragraph({ alignment: right ? AlignmentType.RIGHT : AlignmentType.LEFT, children: runs(String(t), { size: 18, color: hdr ? "FFFFFF" : "000000", bold: hdr }) })],
  });
  const numericCol = (i) => opts.numeric && opts.numeric.includes(i);
  const hl = opts.highlight ?? -1;
  return new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, cantSplit: true, children: headers.map((h, i) => cell(h, widths[i], true, numericCol(i))) }),
      ...rows.map((r, ri) => new TableRow({
        cantSplit: true,
        children: r.map((c, i) => {
          const tc = cell(c, widths[i], false, numericCol(i));
          return ri === hl ? new TableCell({ ...tc.options, shading: { fill: LIGHT, type: ShadingType.CLEAR, color: "auto" } }) : tc;
        }),
      })),
    ],
  });
}
const spacer = () => new Paragraph({ children: [], spacing: { after: 120 } });
const f1 = (x) => Number(x).toFixed(1), f2 = (x) => Number(x).toFixed(2);
const usd = (x) => "$" + Number(x).toFixed(1);

// ---------- numbers
const FINAL = M.models["Structured model (final)"], LGB = M.models["LightGBM (outliers trimmed)"];
const CARD = M.models["Rate card (equipment x distance bin)"], LANE = M.models["Lane median"];
const worst = (m) => Math.max(...m.per_fold.map((r) => r.MAE));
const foldRows = Object.entries(M.folds).map(([k, v]) => [k.replace(" (holdout)", " *"), v.train, v.n_train.toLocaleString(), v.test, v.n_test.toLocaleString()]);

// ---------- content
const c = [];
c.push(new Paragraph({ children: [new TextRun({ text: "Freight Rate Prediction", font: FONT, size: 44, bold: true, color: TEAL })], spacing: { after: 40 } }));
c.push(new Paragraph({ children: [new TextRun({ text: "Validation approach, model and December forecast", font: FONT, size: 26, color: GREY })], spacing: { after: 60 } }));
c.push(new Paragraph({ children: [new TextRun({ text: "Spotter Labs ML Engineer Assessment", font: FONT, size: 20, color: GREY })], spacing: { after: 240 }, border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: TEAL, space: 6 } } }));

c.push(h1("1. Summary"));
c.push(para("The task is to predict the posted rate of 12,000 loads dated Nov-Dec 2025 using 48,000 labelled loads from Jan-Oct 2025. Because the final predictions lie **after** all labelled data, this is a forecast, and the model was validated chronologically."));
c.push(bullet(`**Result.** On the Sep-Oct holdout the final model has MAE **${usd(FINAL.holdout.MAE)}** (MAPE ${f2(FINAL.holdout["MAPE%"])}%), against ${usd(CARD.holdout.MAE)} for a rate-card baseline and $127.9 for my first untuned LightGBM. Across four rolling folds the MAE is stable at $85-90.`));
c.push(bullet(`**Model.** A ridge regression on log($/mile) with a small number of interpretable terms: distance curve by equipment, weight, the daily market index, a time trend, a quarter-end surge and city/lane effects. It extrapolates into Nov-Dec, which tree models cannot.`));
c.push(bullet(`**A leaking column was removed.** \`quote_signal\` is a copy of the label inside the training data and carries no information in the validation data. Any cross-validation on train would reward it, so I excluded it from every model (section 3.3).`));
c.push(bullet(`**Error floor.** About 1.35% of labels are implausible outliers that no feature explains. They contribute roughly $53 of the $85.5 holdout MAE; excluding them, MAE is ${usd(FINAL.holdout.MAE_excl_outliers)}.`));

c.push(h1("2. Data and findings"));
c.push(h2("2.1 Data-quality issues and how each was handled"));
c.push(table(["Issue", "Evidence", "Handling"], [
  ["Label leak: quote_signal", "Corr with $/mile is +0.95 to +0.96 or -0.97 to -0.99 within each month in train; 0.01 (vs distance) in validation", "Excluded from all models"],
  ["Label outliers", "646 train loads (1.35%) with $/mile above 5 or below 1; uniform over time, not predictable", "Dropped from training only; kept in every test metric"],
  ["Cities unseen in train", "8 validation cities (12% of validation loads) never appear in train", "No city-identity features; unseen cities take a distance-weighted average of nearby cities' effects"],
  ["Negative weights", "292 train / 145 validation rows with a negative sign, plausible magnitudes", "Absolute value"],
  ["Missing values", "Weight 300 / 165; market_index 374 / 249 (train / validation)", "Weight effect set to 0; market_index replaced by the daily mean"],
  ["Clipped values", "Weight stacked at 47,500 (1,204 train rows); 69 distances floored at exactly 70 mi", "Flagged; no extra effect found beyond clipping"],
  ["lat/lon not real geography", "One coordinate pair per city, clipped at lat 25.5 / lon -69.5; haversine vs distance ratio up to 78", "Used only as a per-city constant for neighbour lookup; distance column used for mileage"],
], [2150, 4310, 2900]));
c.push(spacer());
c.push(h2("2.2 What drives the rate"));
c.push(bullet("**Distance** dominates (correlation 0.91 with rate). $/mile falls from about 2.9 for hauls under 150 miles to 1.9 above 2,000 miles, so I model rate per mile."));
c.push(bullet("**Equipment:** Dry Van is about 2.12 $/mile, Flatbed 2.29, Reefer 2.38."));
c.push(bullet("**Market:** the daily mean of `market_index` is smooth (within-day std 0.025 vs 0.167 between days) and moves the rate with a slope of about 0.14 in log terms. Its weekly cycle accounts for the day-of-week pattern. The index peaks in May (1.30) and falls to about 0.92 in Nov-Dec, below most of the training range."));
c.push(bullet("**Time structure:** a linear trend of about +2% per 100 days, plus a **quarter-end surge** where rates ramp up over the last ~30 days of a quarter (peak uplift Dry Van 2.4%, Reefer 4.8%, Flatbed 7.7%)."));
c.push(bullet("**Weight** has an S-shaped effect (flat below ~12,000 lb, saturating above ~42,000 lb), and there is a small, stable city effect (about 2%). I found no holiday effect."));
c.push(figure("reports/figures/distributions.png", 600, 175, "Distribution of rate per mile, weight, and quote_signal leak by month"));
c.push(caption("Figure 1. Left: log $/mile with a clean core and thin outlier tails. Centre: weight, with clipping spikes at 5,000 and 47,500. Right: correlation of quote_signal with $/mile by month, which flips sign and reveals the leak."));

c.push(h1("3. Validation and train/test split"));
c.push(h2("3.1 Why a chronological split"));
c.push(para("`train_test.csv` covers Jan 1 to Oct 31 and `validation.csv` covers Nov 1 to Dec 31. The final test is therefore a **two-month-ahead forecast into a different market regime** (the index drifts from 1.3 in May to 0.92 in Nov). A random K-fold would let the model interpolate between neighbouring days of the same regime and overstate accuracy, so I did not use one."));
c.push(h2("3.2 Rolling-origin folds"));
c.push(para("I used four expanding-window folds, each validating on the **next two months**, which mirrors the real horizon. Fold 4 (Sep-Oct) is the most recent and closest to production, so it is the headline number. The other folds show whether the result is stable across market regimes."));
c.push(figure("reports/figures/cv_folds.png", 600, 196, "Rolling-origin validation folds"));
c.push(caption("Figure 2. Expanding training windows (teal) and two-month validation folds (orange). The final model trains on all labelled data and predicts Nov-Dec (blue)."));
c.push(table(["Fold", "Train window", "Train rows", "Validation window", "Validation rows"], foldRows, [1900, 1900, 1400, 2160, 2000], { numeric: [2, 4] }));
c.push(caption("* headline holdout. Labels have no reporting lag, so no gap between train and validation is needed."));
c.push(para("**Leakage controls.** Everything learned from labels (spline knots, coefficients, city and lane effects, outlier trimming) is fitted inside the training window of each fold. An assertion in the code fails if any training date reaches the validation window. The only date-level market input is the daily mean of `market_index`, computed from feature columns with no labels, and it is available for Nov-Dec because the validation file contains `market_index`. Outliers are removed from training rows only; they stay in every validation metric, since the real test labels will contain them."));
c.push(h2("3.3 The quote_signal leak, and what validation cannot catch"));
c.push(para("`quote_signal` correlates about +0.95 with $/mile in Jan, Feb, Mar, Jun and Sep, about -0.98 in Apr, May, Jul and Oct (the sign flips by month), and about 0 in Aug. In the validation file its correlation with distance is 0.01, whereas in train it is about -0.8 or +0.8. It is a copy of the label in train and noise in validation. A model that used it would score well in every fold and then fail on the real predictions, because the folds share the leak. One of the modelling experiments flagged it; I confirmed it by checking the feature's relationship with the label month by month, and its behaviour in validation. The market variants of my first LightGBM runs used it, and it is excluded from everything reported here."));
c.push(h2("3.4 Metrics"));
c.push(para("The client metric is not stated, so I report MAE, MAPE, RMSE, WAPE, bias and R-squared on the **dollar rate**, and MAE with and without the outlier loads. The model optimises the median, which minimises MAE."));
c.push(para("**Honest caveat.** The model's settings came from exploratory analysis that looked at all four folds. The fold results are therefore not a fully untouched test, and I expect the real error to be slightly higher, particularly for the quadratic time term and the quarter-end surge, which rest on three quarter-ends."));

c.push(h1("4. Model and results"));
c.push(h2("4.1 Choice of model"));
c.push(para("My first model was a LightGBM on log($/mile). It beat a rate card by only a few dollars and was unstable across folds (MAE 135 to 228). Two causes explained most of that: trees clamp at the edge of the training range and so cannot follow the trend and market drift, and unpredictable outliers distorted leaf values. The final model is a **ridge regression on log($/mile)**:"));
c.push(bullet("a cubic spline of log distance, separately for each equipment type;"));
c.push(bullet("a weight term, per-load `market_index`, a linear time trend and the quarter-end ramp (with an amplitude for each equipment type);"));
c.push(bullet("a ridge-shrunk effect for each pickup and delivery city (one symmetric effect) and a shrunk lane effect;"));
c.push(bullet("training on loads with $/mile in [1, 5], plus a second pass that drops about 30 residual outliers."));
c.push(para("Predictions are exp(prediction) multiplied by distance. The `blend` time setting averages a linear and a quadratic trend in log space as a hedge. Quadratic scored slightly better in every fold but extrapolates curvature, adding 1-3% by late December."));
c.push(h2("4.2 Results"));
const row = (n, m, extra) => [n, usd(m.holdout.MAE), f2(m.holdout["MAPE%"]) + "%", f1(m.holdout.RMSE), usd(m.mean4.MAE), usd(worst(m))];
c.push(table(["Model", "Holdout MAE", "Holdout MAPE", "Holdout RMSE", "4-fold MAE", "Worst fold MAE"], [
  row("Rate card (equipment x distance bin)", CARD),
  row("Lane median", LANE),
  ["Initial LightGBM (untuned, no trimming)", "$127.9", "5.58%", "638.7", "$163.6", "$228.4"],
  row("LightGBM, outliers trimmed", LGB),
  row("Structured ridge model (final)", FINAL),
], [3300, 1160, 1200, 1200, 1250, 1250], { numeric: [1, 2, 3, 4, 5], highlight: 4 }));
c.push(caption("Table 1. Holdout = Sep-Oct. The initial LightGBM row is from my first run (month and day-of-year features, no outlier trimming) and is shown for reference."));
c.push(figure("reports/figures/model_comparison.png", 580, 232, "MAE by fold and model"));
c.push(caption("Figure 3. MAE by validation fold. The structured model stays between $85 and $90 in every fold."));
c.push(para(`On the holdout the final model also has R-squared ${f2(FINAL.holdout.R2)}, WAPE ${f2(FINAL.holdout["WAPE%"])}% and MAE ${usd(FINAL.holdout.MAE_excl_outliers)} excluding outlier loads. By segment, MAE is ${usd(M.breakdown.equipment.find((r) => r.equipment === "Dry Van").MAE)} for Dry Van, ${usd(M.breakdown.equipment.find((r) => r.equipment === "Flatbed").MAE)} for Flatbed and ${usd(M.breakdown.equipment.find((r) => r.equipment === "Reefer").MAE)} for Reefer. MAPE is between 3.4% and 4.1% in every distance bucket.`));
c.push(h2("4.3 Bias"));
c.push(para("The first model under-predicted by about $90 per load. Most of that came from outliers contaminating training, not from the log retransformation. After trimming, holdout bias is -$38. What remains is largely the roughly $30 average contribution of the unpredictable high outliers, plus some market drift. Scaling predictions up removes bias but costs accuracy, so I kept the factor at 1.0:"));
c.push(table(["Scale factor", "Holdout MAE", "Holdout bias", "Holdout RMSE", "4-fold MAE"],
  Object.entries(M.scale_sweep).map(([k, v]) => [k === "1" || k === "1.0" ? "1.0 (used)" : k, usd(v.holdout_MAE), "-$" + Math.abs(v.holdout_bias).toFixed(1), f1(v.holdout_RMSE), usd(v.mean4_MAE)]),
  [2000, 1840, 1840, 1840, 1840], { numeric: [1, 2, 3, 4], highlight: 0 }));
c.push(caption("Table 2. A larger factor (about 1.006 to 1.011) reduces bias and RMSE slightly but raises MAE and MAPE. `python src/predict.py --scale 1.006` applies it if the client metric is RMSE-like."));

c.push(h1("5. December chart"));
c.push(para("`score.py` fixes the load (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb) and varies only the date. The model sees no market columns for these rows, so it looks up each date's `market_index` from the daily table built from `validation.csv`. The date therefore moves the prediction through the market state, the trend and the quarter-end ramp."));
c.push(figure("scorer_results/candidate_december.png", 600, 188, "December 2025 predicted rate chart"));
c.push(caption("Figure 4. Predicted rate for the fixed load, Dec 1-31, produced by score.py. Range $839-$892; Dec 1 $839, Dec 15 $855, Dec 31 $892."));
c.push(bullet("**Plausibility.** The 21 Dry Van loads on this lane in training averaged $823 (range $758-$934)."));
c.push(bullet("**Weekly cycle.** The roughly $10-20 swings follow the market index's weekly pattern (peaks near Thursday, troughs on weekends)."));
c.push(bullet("**Late-December rise.** It rests on the quarter-end surge seen at the March, June and September quarter-ends. December's quarter-end cannot be validated, since the data stops in October. If it does not recur, late-December values could be roughly 2-3% too high."));

c.push(h1("6. Limitations"));
c.push(bullet("The trend and quarter-end terms are extrapolated into a period with no labels; the evidence is three quarter-ends and ten months of trend."));
c.push(bullet("Outliers set a floor of about $53 on MAE and cannot be predicted from the features; the model targets the median, so it runs slightly low on average."));
c.push(bullet("Model settings were fixed after looking at all four folds, so reported errors are mildly optimistic (section 3.4)."));
c.push(bullet("The model gives point predictions only, with no intervals."));

c.push(h1("7. Reproducing the results"));
c.push(para("`pip install -r requirements.txt`, then:"));
["python src/eda.py", "python src/run_validation.py", "python src/predict.py", "python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv"].forEach((l) =>
  c.push(new Paragraph({ children: [new TextRun({ text: l, font: "Consolas", size: 19 })], spacing: { after: 40 }, indent: { left: 360 }, shading: { fill: "F2F5F6", type: ShadingType.CLEAR, color: "auto" } })));

const doc = new Document({
  creator: "Candidate", title: "Freight Rate Prediction Report",
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: TEAL }, paragraph: { spacing: { before: 320, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 23, bold: true, color: "1F2D31" }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1260, bottom: 1260, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Page ", font: FONT, size: 16, color: GREY }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: GREY })] })] }) },
    children: c,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(path.join(R, "Freight_Rate_Report.docx"), b); console.log("wrote reports/Freight_Rate_Report.docx"); });
