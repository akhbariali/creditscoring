# Related credit-scoring projects

Reviewed public GitHub READMEs on 2026-12-02 after searching for credit scoring
and WOE. This is a documentation comparison, not a benchmark, code audit or
endorsement of the repositories' performance or production-readiness claims.
No external code or model results were copied into this project.

| Repository and inspected source | Described capabilities | Relationship to this project |
| --- | --- | --- |
| [ShichenXie/scorecardpy](https://github.com/ShichenXie/scorecardpy/blob/master/README.md) | German Credit example, IV filtering, WOE binning and manual adjustment, logistic scorecards, KS/ROC and PSI | Good reference for traditional scorecard workflow and future bin review/stability monitoring. Our current quantile bins do not include interactive adjustment or PSI. |
| [guillermo-navas-palencia/optbinning](https://github.com/guillermo-navas-palencia/optbinning/blob/develop/README.rst) | Optimization-based binning, monotonic constraints, WOE/IV tables, scorecard tutorials, special/missing bins | A more advanced alternative if simple quantile bins prove insufficient. This project intentionally does not add a solver dependency or claim optimal/monotonic bins. |
| [JGFuentesC/woe_credit_scoring](https://github.com/JGFuentesC/woe_credit_scoring/blob/main/README.md) | WOE pipeline, IV selection, optional monotonicity, logistic/PDO scoring, isotonic calibration, explanations and validation reports | Similar educational concepts; our implementation separately demonstrates CSV/JSON/XML ingestion, SQLite analysis and FastAPI, and uses optional sigmoid calibration. |

## What to learn from the comparison

WOE, IV, logistic regression and PDO are recognizable credit-scorecard concepts,
not special requirements invented for this repository. Domain-specific bin review,
monotonicity and population stability are reasonable extensions after examining
real-data results; they are not implemented here.

Examples still need leakage review. In the inspected scorecardpy README,
`woebin(dt_s, ...)` uses the full filtered dataset even though train/test objects
have been created. Copying that example literally would let held-out labels
influence binning. Fit bins, IV-based selection and every learned transformation
on training data only, then apply fixed mappings to validation/test.

Do not compare AUC values from different datasets or split protocols as if they
ranked the libraries. Check each repository's current license before reusing code.
Library installation is unnecessary for running this repository.

## توضیح فارسی

سه README عمومی بالا واقعاً بررسی شده‌اند؛ این بررسی به معنی اجرای کد آن‌ها یا
تأیید کیفیت مدل‌هایشان نیست. مسیر فعلی پروژه با مفاهیم رایج WOE، IV، لجستیک و
امتیازدهی PDO هم‌خوان است. تفاوت مهم این است که فعلاً دسته‌بندی ما چندکی و ساده
است و PSI یا قید یکنواختی ندارد. این قابلیت‌ها فقط در صورت نیاز و پس از تحلیل
دادهٔ واقعی ارزش اضافه‌کردن دارند.

هنگام مطالعهٔ نمونه‌های دیگر، ترتیب fit و split را بررسی کنید. حتی نمونهٔ README
ممکن است دسته‌بندی را روی کل داده انجام دهد؛ چنین ترتیبی برای ارزیابی مستقل
مناسب نیست. نتیجهٔ عددی یک پروژه روی دیتاست دیگر هم معیار مقایسهٔ مدل ما نیست.
