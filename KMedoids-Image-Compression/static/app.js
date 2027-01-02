/* K-Medoids Image Compression Studio — Bilingual (FA/EN) Vanilla JS Controller */

const I18N = {
  en: {
    pageTitle: "K-Medoids Image Compression Studio — PAM & CLARA",
    "header.title": "K-Medoids Compression Studio",
    "header.subtitle": "Pure NumPy PAM & CLARA · Color Quantization & Slide 37 Benchmark",
    "header.badge": "Chapter 8 · Han, Pei, Tong",
    "theme.light": "Light",
    "theme.dark": "Dark",

    "sidebar.imageSource": "Image Source",
    "sidebar.badgeSample": "Sample",
    "sidebar.badgeUpload": "Upload",
    "sidebar.loadingSamples": "Loading samples...",
    "sidebar.noSamples": "No sample images found",
    "sidebar.loadSamplesError": "Could not load samples",
    "sidebar.dropTitle": "Drop JPG, PNG or WEBP here",
    "sidebar.dropSub": "or click to browse your computer",
    "sidebar.useSample": "Use sample",
    "sidebar.controlsTitle": "K-Medoids (CLARA)",
    "sidebar.pureNumpy": "Pure NumPy",
    "sidebar.kLabel": "Number of Colors (K)",
    "sidebar.metricLabel": "Distance Metric",
    "sidebar.metricEuclidean": "Euclidean (L₂)",
    "sidebar.metricManhattan": "Manhattan (L₁)",
    "sidebar.sampleSizeLabel": "CLARA Sample Size",
    "sidebar.trialsLabel": "CLARA Trials",
    "sidebar.seedLabel": "Random Seed",
    "sidebar.compressBtn": "Compress Image (K={k})",
    "sidebar.slide37Btn": "Generate Slide 37 Grid",
    "sidebar.slide37Hint": "Slide 37 runs K ∈ {10, 8, 6, 4, 2} side-by-side.",

    "tabs.studio": "Interactive Studio",
    "tabs.slide37": "Slide 37 Comparison Grid",
    "tabs.theory": "Theory & PAM / CLARA",

    "kpi.colors": "Colors (K)",
    "kpi.waiting": "Waiting to run",
    "kpi.bppSub": "{bpp} bits/px (vs {orig})",
    "kpi.psnr": "PSNR",
    "kpi.psnrSub": "Peak Signal-to-Noise",
    "kpi.mse": "MSE",
    "kpi.mseSub": "RGB Channel Error",
    "kpi.ratio": "Compression Ratio",
    "kpi.ratioSub": "Theoretical bit-depth",
    "kpi.savingSub": "{pct}% theoretical saving",
    "kpi.runtime": "Runtime",
    "kpi.runtimeSub": "CLARA + PAM",
    "kpi.runtimeMeta": "{trials} trials · {sample} px",

    "studio.compareTitle": "Before / After Split Comparison",
    "studio.compareSub": "Drag the center handle left or right to compare Original RGB vs. K-Medoids Compressed pixels.",
    "studio.downloadBtn": "Download PNG",
    "studio.emptyPrompt": "Select an image and click <strong>Compress Image</strong> to inspect the result.",
    "studio.originalTag": "Original (24-bit)",
    "studio.compressedTag": "K-Medoids (K={k}, {metric})",
    "studio.loaderDefault": "Running pure NumPy CLARA K-Medoids...",
    "studio.loaderCompress": "Running CLARA K-Medoids (K={k}, {metric})...",
    "studio.loaderSlide37": "Generating Slide 37 comparison grid...",

    "palette.title": "Extracted Medoid Color Palette",
    "palette.sub": "Every swatch below is a genuine pixel sampled from the original image (click any swatch to copy HEX).",
    "palette.empty": "Medoid color swatches will appear here after compression.",
    "palette.metaZero": "0 medoids",
    "palette.metaCount": "{n} real pixel medoids",
    "palette.copyTitle": "Click to copy {hex}",

    "slide37.title": "Chapter 8, Slide 37 — Color Segmentation Benchmark",
    "slide37.sub": "Comparing Original 24-bit RGB against K-Medoids quantization with 10, 8, 6, 4, and 2 real pixel medoids.",
    "slide37.runBtn": "Run Benchmark",
    "slide37.loading": "Running K-Medoids across K = 10, 8, 6, 4, 2...",
    "slide37.emptyPrompt": "Click <strong>Generate Slide 37 Grid</strong> in the sidebar to compute Original + 10, 8, 6, 4, 2 color images.",
    "slide37.totalRuntime": "Total: {ms} ms",
    "slide37.originalTitle": "Original Image",
    "slide37.originalBadge": "24-bit RGB",
    "slide37.reference": "Reference",
    "slide37.fullSpectrum": "Full color spectrum",
    "slide37.colorsTitle": "{k} Colors",
    "slide37.cardInspectTitle": "Click to inspect K={k} in the Before/After slider",
    "slide37.chartTitle": "PSNR & Compression Ratio vs. K",
    "slide37.chartSub": "Visual fidelity grows with K while theoretical compression ratio decreases.",
    "slide37.chartPsnrLabel": "PSNR (dB)",
    "slide37.chartRatioLabel": "Compression Ratio (×)",
    "slide37.chartRatioAxis": "Ratio (×)",
    "slide37.tableTitle": "Comparative Metrics Table",
    "slide37.tableSub": "Click a row to load that K-level into the interactive slider.",
    "slide37.tableEmpty": "No benchmark data yet.",
    "slide37.rowInspectTitle": "Inspect K={k} in Interactive Studio",

    "table.k": "K",
    "table.mse": "MSE",
    "table.psnr": "PSNR (dB)",
    "table.ratio": "Ratio",
    "table.saved": "Saved",
    "table.time": "Time",

    "theory.c1Kicker": "Color Quantization",
    "theory.c1Title": "Why K-Medoids Instead of K-Means?",
    "theory.c1Body": "In RGB image compression, each pixel is a point in 3D color space <code>(R, G, B) ∈ [0, 255]³</code>. While <strong>K-Means</strong> replaces pixels with synthetic arithmetic averages (centroids that may not exist in the original image and are sensitive to extreme outlier pixels), <strong>K-Medoids</strong> restricts every cluster representative to be an <strong>actual pixel from the original image</strong>.",
    "theory.c1Li1": "<strong>Real Pixel Representatives:</strong> Guaranteed palette fidelity — no invented blended colors.",
    "theory.c1Li2": "<strong>Outlier Robustness:</strong> Minimizes sum of absolute dissimilarities instead of squared deviations from a mean.",
    "theory.c1Li3": "<strong>Flexible Metrics:</strong> Works identically with Euclidean (L₂) and Manhattan (L₁) distances.",
    "theory.c2Kicker": "Slide 28 · PAM Complexity",
    "theory.c2Title": "Partitioning Around Medoids (PAM)",
    "theory.c2Body": "Classic PAM initializes <em>K</em> medoids and iteratively assigns each point to its nearest medoid, then updates each cluster's medoid to the member minimizing total intra-cluster distance:",
    "theory.c2Footer": "Because evaluating swaps over all <em>n</em> pixels scales as <strong>O(K(n − K)²)</strong> per iteration, running pure PAM directly on a 600×400 image (240,000 pixels) is computationally prohibitive.",
    "theory.c3Kicker": "Slide 29 · Scalability",
    "theory.c3Title": "CLARA (Clustering LARge Applications)",
    "theory.c3Body": "CLARA overcomes PAM's quadratic bottleneck through repeated subsampling:",
    "theory.c3Li1": "Draw <code>n_samples</code> (e.g., 5) independent random subsamples of size <code>sample_size</code> (e.g., 400 pixels).",
    "theory.c3Li2": "Run exact pure-NumPy <strong>PAM</strong> (with K-Medoids++ seeding) on each subsample.",
    "theory.c3Li3": "Score every candidate medoid set across <strong>all pixels</strong> of the image using chunked vectorized distance calculations.",
    "theory.c3Li4": "Select the candidate medoid set with the lowest total cost.",
    "theory.c4Kicker": "Evaluation Metrics",
    "theory.c4Title": "MSE, PSNR & Compression Ratio",
    "theory.c4Footer": "Original images store 24 bits/pixel (8 bits × 3 RGB channels). Quantized images store a <code>⌈log₂K⌉</code>-bit index per pixel plus a tiny <code>K × 24</code>-bit palette table.",

    "footer.left": "Built from scratch with Pure NumPy, Pillow, FastAPI & Vanilla JS",
    "footer.right": "No scikit-learn · No cv2.kmeans · Chapter 8 Data Mining",

    "status.invalidImage": "Please upload a valid image file (JPG, PNG, or WEBP).",
    "status.samplesError": "Failed to load sample images: {msg}",
    "status.selectFirst": "Select a sample image or upload a custom image first.",
    "status.compressSuccess": "Compressed {name} to K={k} real medoids in {ms} ms.",
    "status.compressError": "Compression failed: {msg}",
    "status.slide37Success": "Slide 37 grid complete for {name} in {ms} ms.",
    "status.slide37Error": "Slide 37 benchmark failed: {msg}",
    "status.copiedHex": "Copied medoid color {hex} to clipboard.",
    "status.showHex": "Medoid color: {hex} (rgb({rgb}))",
  },

  fa: {
    pageTitle: "استودیو فشرده‌سازی تصویر K-Medoids — PAM و CLARA",
    "header.title": "استودیو فشرده‌سازی تصویر K-Medoids",
    "header.subtitle": "پیاده‌سازی خالص PAM و CLARA با NumPy · کوانتیزاسیون رنگ و بنچمارک اسلاید ۳۷",
    "header.badge": "فصل ۸ · هان، پی و تونگ",
    "theme.light": "روشن",
    "theme.dark": "تیره",

    "sidebar.imageSource": "منبع تصویر",
    "sidebar.badgeSample": "نمونه",
    "sidebar.badgeUpload": "آپلود",
    "sidebar.loadingSamples": "در حال بارگذاری نمونه‌ها...",
    "sidebar.noSamples": "تصویر نمونه‌ای یافت نشد",
    "sidebar.loadSamplesError": "خطا در بارگذاری تصاویر نمونه",
    "sidebar.dropTitle": "تصویر JPG، PNG یا WEBP را اینجا رها کنید",
    "sidebar.dropSub": "یا برای انتخاب فایل کلیک کنید",
    "sidebar.useSample": "استفاده از تصویر نمونه",
    "sidebar.controlsTitle": "تنظیمات K-Medoids (CLARA)",
    "sidebar.pureNumpy": "خالص NumPy",
    "sidebar.kLabel": "تعداد رنگ‌ها (K)",
    "sidebar.metricLabel": "معیار فاصله",
    "sidebar.metricEuclidean": "اقلیدسی (L₂)",
    "sidebar.metricManhattan": "منهتن (L₁)",
    "sidebar.sampleSizeLabel": "اندازه نمونه CLARA",
    "sidebar.trialsLabel": "تعداد تکرار CLARA",
    "sidebar.seedLabel": "دانه تصادفی",
    "sidebar.compressBtn": "فشرده‌سازی تصویر (K={k})",
    "sidebar.slide37Btn": "تولید گرید اسلاید ۳۷",
    "sidebar.slide37Hint": "اسلاید ۳۷ مقادیر K ∈ {10, 8, 6, 4, 2} را مقایسه می‌کند.",

    "tabs.studio": "استودیو تعاملی",
    "tabs.slide37": "گرید مقایسه اسلاید ۳۷",
    "tabs.theory": "تئوری و الگوریتم PAM / CLARA",

    "kpi.colors": "تعداد رنگ (K)",
    "kpi.waiting": "در انتظار اجرا",
    "kpi.bppSub": "{bpp} بیت/پیکسل (در برابر {orig})",
    "kpi.psnr": "PSNR",
    "kpi.psnrSub": "نسبت اوج سیگنال به نویز",
    "kpi.mse": "MSE",
    "kpi.mseSub": "میانگین مربعات خطای RGB",
    "kpi.ratio": "نسبت فشرده‌سازی",
    "kpi.ratioSub": "نرخ نظری عمق بیت",
    "kpi.savingSub": "{pct}٪ صرفه‌جویی نظری",
    "kpi.runtime": "زمان اجرا",
    "kpi.runtimeSub": "الگوریتم CLARA + PAM",
    "kpi.runtimeMeta": "{trials} تکرار · {sample} پیکسل",

    "studio.compareTitle": "مقایسه قبل / بعد (اسلایدر)",
    "studio.compareSub": "دسته وسط را به چپ یا راست بکشید تا تصویر اصلی RGB با تصویر فشرده‌شده K-Medoids مقایسه شود.",
    "studio.downloadBtn": "دانلود PNG",
    "studio.emptyPrompt": "یک تصویر انتخاب کنید و روی <strong>فشرده‌سازی تصویر</strong> کلیک نمایید.",
    "studio.originalTag": "اصلی (۲۴ بیتی)",
    "studio.compressedTag": "فشرده‌شده K-Medoids (K={k}، {metric})",
    "studio.loaderDefault": "در حال اجرای CLARA K-Medoids با NumPy...",
    "studio.loaderCompress": "در حال اجرای CLARA K-Medoids (K={k}، {metric})...",
    "studio.loaderSlide37": "در حال تولید گرید مقایسه اسلاید ۳۷...",

    "palette.title": "پالت رنگ مدویدهای استخراج‌شده",
    "palette.sub": "هر رنگ زیر دقیقاً یک پیکسل واقعی از تصویر اصلی است (برای کپی کد HEX کلیک کنید).",
    "palette.empty": "نمونه‌های رنگ مدوید پس از فشرده‌سازی اینجا نمایش داده می‌شوند.",
    "palette.metaZero": "۰ مدوید",
    "palette.metaCount": "{n} مدوید پیکسل واقعی",
    "palette.copyTitle": "کلیک برای کپی {hex}",

    "slide37.title": "فصل ۸، اسلاید ۳۷ — بنچمارک سگمنت‌سازی رنگ",
    "slide37.sub": "مقایسه تصویر اصلی ۲۴ بیتی RGB با کوانتیزاسیون K-Medoids برای ۱۰، ۸، ۶، ۴ و ۲ رنگ واقعی.",
    "slide37.runBtn": "اجرای بنچمارک",
    "slide37.loading": "در حال اجرای K-Medoids برای K = 10, 8, 6, 4, 2...",
    "slide37.emptyPrompt": "روی <strong>تولید گرید اسلاید ۳۷</strong> در نوار کناری کلیک کنید تا تصویر اصلی و ۵ نسخه فشرده تولید شوند.",
    "slide37.totalRuntime": "مجموع: {ms} میلی‌ثانیه",
    "slide37.originalTitle": "تصویر اصلی",
    "slide37.originalBadge": "RGB ۲۴ بیتی",
    "slide37.reference": "مرجع",
    "slide37.fullSpectrum": "طیف کامل رنگ‌ها",
    "slide37.colorsTitle": "{k} رنگ",
    "slide37.cardInspectTitle": "کلیک برای بررسی K={k} در اسلایدر قبل/بعد",
    "slide37.chartTitle": "نمودار PSNR و نسبت فشرده‌سازی بر حسب K",
    "slide37.chartSub": "با افزایش K کیفیت بصری بیشتر می‌شود و نسبت فشرده‌سازی نظری کاهش می‌یابد.",
    "slide37.chartPsnrLabel": "PSNR (دسی‌بل)",
    "slide37.chartRatioLabel": "نسبت فشرده‌سازی (×)",
    "slide37.chartRatioAxis": "نسبت (×)",
    "slide37.tableTitle": "جدول مقایسه معیارها",
    "slide37.tableSub": "برای نمایش هر سطح K در اسلایدر تعاملی، روی ردیف آن کلیک کنید.",
    "slide37.tableEmpty": "هنوز داده‌ای ثبت نشده است.",
    "slide37.rowInspectTitle": "بررسی K={k} در استودیو تعاملی",

    "table.k": "K",
    "table.mse": "MSE",
    "table.psnr": "PSNR (dB)",
    "table.ratio": "نسبت",
    "table.saved": "صرفه‌جویی",
    "table.time": "زمان",

    "theory.c1Kicker": "کوانتیزاسیون رنگ",
    "theory.c1Title": "چرا K-Medoids به جای K-Means؟",
    "theory.c1Body": "در فشرده‌سازی تصویر RGB، هر پیکسل یک نقطه در فضای سه‌بعدی رنگ <code>(R, G, B) ∈ [0, 255]³</code> است. در حالی که <strong>K-Means</strong> پیکسل‌ها را با میانگین‌های مصنوعی (مراکزی که ممکن است در تصویر اصلی وجود نداشته باشند و به داده‌های پرت حساس‌اند) جایگزین می‌کند، <strong>K-Medoids</strong> نماینده هر خوشه را به یک <strong>پیکسل واقعی از تصویر اصلی</strong> محدود می‌کند.",
    "theory.c1Li1": "<strong>نماینده‌های پیکسلی واقعی:</strong> تضمین وفاداری پالت رنگ بدون تولید رنگ‌های ترکیبی غیرواقعی.",
    "theory.c1Li2": "<strong>مقاومت در برابر پرت‌ها:</strong> کمینه‌سازی مجموع فاصله‌ها به جای مجذور انحراف از میانگین.",
    "theory.c1Li3": "<strong>انعطاف‌پذیری در معیار فاصله:</strong> سازگاری کامل با فاصله‌های اقلیدسی (L₂) و منهتن (L₁).",
    "theory.c2Kicker": "اسلاید ۲۸ · پیچیدگی PAM",
    "theory.c2Title": "الگوریتم PAM (Partitioning Around Medoids)",
    "theory.c2Body": "الگوریتم PAM ابتدا <em>K</em> مدوید را انتخاب کرده و در هر تکرار نقاط را به نزدیک‌ترین مدوید تخصیص می‌دهد؛ سپس مدوید هر خوشه را به عضوی تغییر می‌دهد که مجموع فواصل درون‌خوشه‌ای را کمینه کند:",
    "theory.c2Footer": "از آن‌جا که ارزیابی جابه‌جایی روی تمام <em>n</em> پیکسل دارای پیچیدگی <strong>O(K(n − K)²)</strong> در هر تکرار است، اجرای مستقیم PAM روی تصویر ۶۰۰×۴۰۰ (۲۴۰٬۰۰۰ پیکسل) بسیار پرهزینه خواهد بود.",
    "theory.c3Kicker": "اسلاید ۲۹ · مقیاس‌پذیری",
    "theory.c3Title": "الگوریتم CLARA (خوشه‌بندی داده‌های بزرگ)",
    "theory.c3Body": "CLARA گلوگاه مرتبه دوم PAM را با نمونه‌برداری تکراری برطرف می‌کند:",
    "theory.c3Li1": "استخراج <code>n_samples</code> (مثلاً ۵) زیرنمونه تصادفی مستقل با اندازه <code>sample_size</code> (مثلاً ۴۰۰ پیکسل).",
    "theory.c3Li2": "اجرای دقیق <strong>PAM</strong> خالص (با مقداردهی اولیه K-Medoids++) روی هر زیرنمونه.",
    "theory.c3Li3": "ارزیابی هر مجموعه مدوید کاندید روی <strong>تمام پیکسل‌های</strong> تصویر به صورت برداری و دسته‌ای (Chunked).",
    "theory.c3Li4": "انتخاب مجموعه مدویدی که کمترین هزینه کل را دارد.",
    "theory.c4Kicker": "معیارهای ارزیابی",
    "theory.c4Title": "MSE، PSNR و نسبت فشرده‌سازی",
    "theory.c4Footer": "تصویر اصلی ۲۴ بیت به ازای هر پیکسل (۸ بیت × ۳ کانال RGB) ذخیره می‌کند. تصویر کوانتیزه‌شده یک اندیس <code>⌈log₂K⌉</code> بیتی برای هر پیکسل به علاوه یک جدول پالت کوچک <code>K × 24</code> بیتی نگه می‌دارد.",

    "footer.left": "ساخته‌شده از صفر با NumPy خالص، Pillow، FastAPI و Vanilla JS",
    "footer.right": "بدون scikit-learn · بدون cv2.kmeans · داده‌کاوی فصل ۸",

    "status.invalidImage": "لطفاً یک فایل تصویر معتبر (JPG، PNG یا WEBP) بارگذاری کنید.",
    "status.samplesError": "خطا در بارگذاری تصاویر نمونه: {msg}",
    "status.selectFirst": "ابتدا یک تصویر نمونه انتخاب کنید یا فایل خود را بارگذاری نمایید.",
    "status.compressSuccess": "تصویر {name} با K={k} مدوید واقعی در {ms} میلی‌ثانیه فشرده شد.",
    "status.compressError": "فشرده‌سازی ناموفق بود: {msg}",
    "status.slide37Success": "گرید اسلاید ۳۷ برای {name} در {ms} میلی‌ثانیه کامل شد.",
    "status.slide37Error": "بنچمارک اسلاید ۳۷ ناموفق بود: {msg}",
    "status.copiedHex": "کد رنگ {hex} در کلیپ‌بورد کپی شد.",
    "status.showHex": "رنگ مدوید: {hex} (rgb({rgb}))",
  },
};

const state = {
  lang: "en",
  samples: [],
  selectedSample: null,
  uploadedFile: null,
  uploadedPreviewUrl: null,
  metric: "euclidean",
  currentResult: null,
  slide37Data: null,
  sliderPct: 50,
  chart: null,
  busy: false,
};

const el = {};

function cacheElements() {
  const ids = [
    "langToggle",
    "themeToggle", "themeIcon", "themeLabel",
    "sourceBadge", "sampleList", "dropZone", "fileInput",
    "uploadPreviewRow", "uploadThumb", "uploadFileName", "clearUploadBtn",
    "kSlider", "kValue", "compressBtnText",
    "sampleSizeSlider", "sampleSizeValue",
    "nSamplesInput", "nSamplesValue", "seedInput",
    "compressBtn", "slide37Btn", "refreshSlide37Btn",
    "statusBanner",
    "kpiK", "kpiBpp", "kpiPsnr", "kpiMse", "kpiRatio", "kpiSaving", "kpiRuntime", "kpiMeta",
    "dimBadge", "downloadBtn",
    "compareEmpty", "compareContainer", "imgOriginal", "imgCompressed",
    "compareOverlay", "compareHandle", "originalTag", "compressedTag",
    "studioLoader", "studioLoaderText",
    "paletteMeta", "paletteStrip", "paletteGrid",
    "slide37Runtime", "slide37Loader", "slide37Grid", "slide37TableBody",
    "psnrChart",
  ];
  ids.forEach((id) => {
    el[id] = document.getElementById(id);
  });
}

/* ---------- i18n ---------- */
function t(key, params = {}) {
  const dict = I18N[state.lang] || I18N.en;
  let template = dict[key] ?? I18N.en[key] ?? key;
  Object.entries(params).forEach(([k, v]) => {
    template = template.replaceAll(`{${k}}`, String(v));
  });
  return template;
}

function metricLabel(metric) {
  return metric === "manhattan" ? t("sidebar.metricManhattan") : t("sidebar.metricEuclidean");
}

function toLocalizedDigits(value) {
  if (state.lang !== "fa") return String(value);
  return String(value).replace(/\d/g, (d) => "۰۱۲۳۴۵۶۷۸۹"[Number(d)]);
}

function initLanguage() {
  const saved = localStorage.getItem("kmedoids-lang");
  const initial = saved === "fa" || saved === "en" ? saved : "en";
  applyLanguage(initial, false);

  el.langToggle.addEventListener("click", () => {
    const next = state.lang === "en" ? "fa" : "en";
    applyLanguage(next, true);
  });
}

function applyLanguage(lang, rerenderDynamic = true) {
  state.lang = lang === "fa" ? "fa" : "en";
  localStorage.setItem("kmedoids-lang", state.lang);

  const html = document.documentElement;
  html.setAttribute("lang", state.lang);
  html.setAttribute("dir", state.lang === "fa" ? "rtl" : "ltr");
  document.title = t("pageTitle");

  // Highlight active toggle label
  document.querySelectorAll("[data-lang-opt]").forEach((span) => {
    span.classList.toggle("active", span.dataset.langOpt === state.lang);
  });

  // Translate static text nodes
  document.querySelectorAll("[data-i18n]").forEach((node) => {
    node.textContent = t(node.dataset.i18n);
  });

  // Translate rich HTML nodes
  document.querySelectorAll("[data-i18n-html]").forEach((node) => {
    node.innerHTML = t(node.dataset.i18nHtml);
  });

  // Dynamic header/sidebar labels
  updateThemeLabel();
  el.sourceBadge.textContent = state.uploadedFile
    ? t("sidebar.badgeUpload")
    : t("sidebar.badgeSample");
  el.compressBtnText.textContent = t("sidebar.compressBtn", { k: el.kSlider.value });
  el.originalTag.textContent = t("studio.originalTag");
  el.studioLoaderText.textContent = t("studio.loaderDefault");

  if (!state.currentResult) {
    el.paletteMeta.textContent = t("palette.metaZero");
  }

  if (rerenderDynamic) {
    renderSampleTiles();
    if (state.currentResult) {
      renderStudioResult(state.currentResult);
    }
    if (state.slide37Data) {
      renderSlide37Grid(state.slide37Data);
      renderSlide37Chart(state.slide37Data);
    }
  }
}

/* ---------- Theme ---------- */
function initTheme() {
  const saved = localStorage.getItem("kmedoids-theme") || "dark";
  applyTheme(saved);
  el.themeToggle.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
    if (state.slide37Data) renderSlide37Chart(state.slide37Data);
  });
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("kmedoids-theme", theme);
  updateThemeLabel();
}

function updateThemeLabel() {
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  el.themeIcon.textContent = isDark ? "☀️" : "🌙";
  el.themeLabel.textContent = isDark ? t("theme.light") : t("theme.dark");
}

/* ---------- Tabs & Status ---------- */
function initTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });
}

function activateTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    const active = b.dataset.tab === tabName;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
}

let statusTimer = null;
function showStatus(message, type = "info") {
  clearTimeout(statusTimer);
  el.statusBanner.textContent = message;
  el.statusBanner.className = `status-banner ${type}`;
  if (type === "success") {
    statusTimer = setTimeout(() => {
      el.statusBanner.classList.add("hidden");
    }, 3800);
  }
}

function hideStatus() {
  el.statusBanner.classList.add("hidden");
}

/* ---------- Controls ---------- */
function initControls() {
  el.kSlider.addEventListener("input", () => {
    el.kValue.textContent = el.kSlider.value;
    el.compressBtnText.textContent = t("sidebar.compressBtn", { k: el.kSlider.value });
  });

  el.sampleSizeSlider.addEventListener("input", () => {
    el.sampleSizeValue.textContent = el.sampleSizeSlider.value;
  });

  el.nSamplesInput.addEventListener("input", () => {
    el.nSamplesValue.textContent = el.nSamplesInput.value;
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.metric = btn.dataset.metric;
    });
  });

  el.compressBtn.addEventListener("click", () => runCompress());
  el.slide37Btn.addEventListener("click", () => {
    activateTab("slide37");
    runSlide37Grid();
  });
  el.refreshSlide37Btn.addEventListener("click", () => runSlide37Grid());
  el.downloadBtn.addEventListener("click", downloadCompressedPng);

  // Drag & Drop Upload
  el.dropZone.addEventListener("click", () => el.fileInput.click());
  el.dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.fileInput.click();
    }
  });
  el.fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) setUploadedFile(file);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    el.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    el.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.remove("dragover");
    });
  });
  el.dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) setUploadedFile(file);
  });

  el.clearUploadBtn.addEventListener("click", clearUploadedFile);
}

function setUploadedFile(file) {
  if (!file.type.startsWith("image/")) {
    showStatus(t("status.invalidImage"), "error");
    return;
  }
  if (state.uploadedPreviewUrl) {
    URL.revokeObjectURL(state.uploadedPreviewUrl);
  }
  state.uploadedFile = file;
  state.uploadedPreviewUrl = URL.createObjectURL(file);
  el.uploadThumb.src = state.uploadedPreviewUrl;
  el.uploadFileName.textContent = file.name;
  el.uploadPreviewRow.classList.remove("hidden");
  el.sourceBadge.textContent = t("sidebar.badgeUpload");
  document.querySelectorAll(".sample-tile").forEach((tEl) => tEl.classList.remove("active"));
  hideStatus();
}

function clearUploadedFile() {
  if (state.uploadedPreviewUrl) {
    URL.revokeObjectURL(state.uploadedPreviewUrl);
  }
  state.uploadedFile = null;
  state.uploadedPreviewUrl = null;
  el.fileInput.value = "";
  el.uploadPreviewRow.classList.add("hidden");
  el.sourceBadge.textContent = t("sidebar.badgeSample");
  renderSampleTiles();
}

/* ---------- Samples ---------- */
async function loadSamples() {
  try {
    const resp = await fetch("/api/samples");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    state.samples = data.samples || [];
    state.selectedSample = data.default_sample || state.samples[0]?.name || null;
    renderSampleTiles();
  } catch (err) {
    el.sampleList.innerHTML = `<div class="sample-skeleton">${t("sidebar.loadSamplesError")}</div>`;
    showStatus(t("status.samplesError", { msg: err.message }), "error");
  }
}

function renderSampleTiles() {
  if (!state.samples.length) {
    el.sampleList.innerHTML = `<div class="sample-skeleton">${t("sidebar.noSamples")}</div>`;
    return;
  }
  el.sampleList.innerHTML = "";
  state.samples.forEach((sample) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-tile" + (!state.uploadedFile && state.selectedSample === sample.name ? " active" : "");
    btn.title = `${sample.name} (${sample.width}×${sample.height}, ${sample.file_size_kb} KB)`;
    btn.innerHTML = `
      <img src="${sample.url}" alt="${sample.name}" loading="lazy" />
      <span class="sample-tile-name" dir="ltr">${sample.name}</span>
    `;
    btn.addEventListener("click", () => {
      state.selectedSample = sample.name;
      if (state.uploadedFile) {
        clearUploadedFile();
      } else {
        renderSampleTiles();
      }
    });
    el.sampleList.appendChild(btn);
  });
}

/* ---------- FormData Builder ---------- */
function buildFormData(includeK = true) {
  const form = new FormData();
  if (state.uploadedFile) {
    form.append("file", state.uploadedFile);
  } else if (state.selectedSample) {
    form.append("sample_name", state.selectedSample);
  }
  if (includeK) {
    form.append("k", el.kSlider.value);
  }
  form.append("metric", state.metric);
  form.append("sample_size", el.sampleSizeSlider.value);
  form.append("n_samples", el.nSamplesInput.value);
  form.append("random_seed", el.seedInput.value || "42");
  return form;
}

function setBusy(isBusy, loaderText = t("studio.loaderDefault")) {
  state.busy = isBusy;
  el.compressBtn.disabled = isBusy;
  el.slide37Btn.disabled = isBusy;
  el.refreshSlide37Btn.disabled = isBusy;
  el.studioLoaderText.textContent = loaderText;
}

/* ---------- Single Compression ---------- */
async function runCompress() {
  if (state.busy) return;
  if (!state.uploadedFile && !state.selectedSample) {
    showStatus(t("status.selectFirst"), "error");
    return;
  }

  hideStatus();
  activateTab("studio");
  setBusy(
    true,
    t("studio.loaderCompress", {
      k: el.kSlider.value,
      metric: metricLabel(state.metric),
    })
  );
  el.studioLoader.classList.remove("hidden");

  try {
    const resp = await fetch("/api/compress", {
      method: "POST",
      body: buildFormData(true),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || `Server error (${resp.status})`);
    }
    state.currentResult = data;
    renderStudioResult(data);
    showStatus(
      t("status.compressSuccess", {
        name: data.source_name,
        k: data.k,
        ms: data.execution_time_ms.toFixed(1),
      }),
      "success"
    );
  } catch (err) {
    showStatus(t("status.compressError", { msg: err.message }), "error");
  } finally {
    el.studioLoader.classList.add("hidden");
    setBusy(false);
  }
}

function renderStudioResult(data) {
  const comp = data.compression;
  el.kpiK.textContent = String(data.k);
  el.kpiBpp.textContent = t("kpi.bppSub", { bpp: comp.index_bpp, orig: comp.original_bpp });
  el.kpiPsnr.textContent = data.psnr_is_infinite ? "∞ dB" : `${data.psnr_db.toFixed(2)} dB`;
  el.kpiMse.textContent = data.mse.toFixed(2);
  el.kpiRatio.textContent = `${comp.compression_ratio.toFixed(2)}×`;
  el.kpiSaving.textContent = t("kpi.savingSub", { pct: comp.space_saving_pct.toFixed(1) });
  el.kpiRuntime.textContent = `${data.execution_time_ms.toFixed(0)} ms`;
  el.kpiMeta.textContent = t("kpi.runtimeMeta", {
    trials: data.n_samples,
    sample: data.sample_size,
  });

  el.dimBadge.textContent = `${comp.width} × ${comp.height} px`;
  el.originalTag.textContent = t("studio.originalTag");
  el.compressedTag.textContent = t("studio.compressedTag", {
    k: data.k,
    metric: metricLabel(data.metric),
  });

  el.imgOriginal.src = data.original_image;
  el.imgCompressed.src = data.compressed_image;
  el.compareEmpty.classList.add("hidden");
  el.compareContainer.classList.remove("hidden");
  el.downloadBtn.disabled = false;
  updateSliderPosition(state.sliderPct);

  renderPalette(data.palette);
}

function renderPalette(palette) {
  el.paletteMeta.textContent = t("palette.metaCount", { n: palette.length });
  el.paletteStrip.innerHTML = "";
  el.paletteGrid.innerHTML = "";

  palette.forEach((item) => {
    const seg = document.createElement("div");
    seg.className = "palette-strip-seg";
    seg.style.width = `${Math.max(item.percentage, 0.5)}%`;
    seg.style.background = item.hex;
    seg.title = `${item.hex} — ${item.percentage.toFixed(2)}%`;
    el.paletteStrip.appendChild(seg);

    const card = document.createElement("button");
    card.type = "button";
    card.className = "swatch-card";
    card.title = t("palette.copyTitle", { hex: item.hex });
    card.innerHTML = `
      <span class="swatch-box" style="background:${item.hex}"></span>
      <span class="swatch-info">
        <span class="swatch-hex">
          <span>${item.hex}</span>
          <span>${item.percentage.toFixed(1)}%</span>
        </span>
        <span class="swatch-rgb">rgb(${item.rgb.join(", ")})</span>
        <span class="swatch-bar" dir="ltr">
          <span class="swatch-bar-fill" style="width:${Math.min(100, item.percentage)}%; background:${item.hex}"></span>
        </span>
      </span>
    `;
    card.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(item.hex);
        showStatus(t("status.copiedHex", { hex: item.hex }), "success");
      } catch {
        showStatus(t("status.showHex", { hex: item.hex, rgb: item.rgb.join(", ") }), "success");
      }
    });
    el.paletteGrid.appendChild(card);
  });
}

function downloadCompressedPng() {
  if (!state.currentResult) return;
  const link = document.createElement("a");
  const baseName = (state.currentResult.source_name || "image").replace(/\.[^.]+$/, "");
  link.href = state.currentResult.compressed_image;
  link.download = `${baseName}_kmedoids_k${state.currentResult.k}.png`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}

/* ---------- Interactive Before / After Slider (Always LTR) ---------- */
function initCompareSlider() {
  let dragging = false;

  const updateFromClientX = (clientX) => {
    const rect = el.compareContainer.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.min(100, Math.max(0, ((clientX - rect.left) / rect.width) * 100));
    updateSliderPosition(pct);
  };

  el.compareHandle.addEventListener("pointerdown", (e) => {
    dragging = true;
    el.compareHandle.setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  });

  el.compareContainer.addEventListener("pointerdown", (e) => {
    dragging = true;
    updateFromClientX(e.clientX);
  });

  window.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    updateFromClientX(e.clientX);
  });

  window.addEventListener("pointerup", () => {
    dragging = false;
  });

  el.compareHandle.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") {
      updateSliderPosition(Math.max(0, state.sliderPct - 3));
    } else if (e.key === "ArrowRight") {
      updateSliderPosition(Math.min(100, state.sliderPct + 3));
    }
  });
}

function updateSliderPosition(pct) {
  state.sliderPct = pct;
  el.compareOverlay.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
  el.compareHandle.style.left = `${pct}%`;
  el.compareHandle.setAttribute("aria-valuenow", String(Math.round(pct)));
}

/* ---------- Slide 37 Grid ---------- */
async function runSlide37Grid() {
  if (state.busy) return;
  if (!state.uploadedFile && !state.selectedSample) {
    showStatus(t("status.selectFirst"), "error");
    return;
  }

  hideStatus();
  setBusy(true, t("studio.loaderSlide37"));
  el.slide37Loader.classList.remove("hidden");

  try {
    const resp = await fetch("/api/slide37-grid", {
      method: "POST",
      body: buildFormData(false),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || `Server error (${resp.status})`);
    }
    state.slide37Data = data;
    renderSlide37Grid(data);
    renderSlide37Chart(data);
    showStatus(
      t("status.slide37Success", {
        name: data.source_name,
        ms: data.total_runtime_ms.toFixed(0),
      }),
      "success"
    );
  } catch (err) {
    showStatus(t("status.slide37Error", { msg: err.message }), "error");
  } finally {
    el.slide37Loader.classList.add("hidden");
    setBusy(false);
  }
}

function renderSlide37Grid(data) {
  el.slide37Runtime.textContent = t("slide37.totalRuntime", {
    ms: data.total_runtime_ms.toFixed(0),
  });
  el.slide37Grid.innerHTML = "";

  // Card 1: Original
  const origCard = document.createElement("article");
  origCard.className = "s37-card is-original";
  origCard.innerHTML = `
    <div class="s37-img-wrap">
      <img src="${data.original_image}" alt="${t("slide37.originalTitle")}" />
    </div>
    <div class="s37-body">
      <div class="s37-title-row">
        <span class="s37-title">${t("slide37.originalTitle")}</span>
        <span class="mono-pill">${t("slide37.originalBadge")}</span>
      </div>
      <div class="s37-stats">
        <span dir="ltr">${data.width}×${data.height} px</span>
        <span>${t("slide37.reference")}</span>
      </div>
      <div class="mini-dots">
        <span class="muted-note">${t("slide37.fullSpectrum")}</span>
      </div>
    </div>
  `;
  el.slide37Grid.appendChild(origCard);

  // Cards 2..6: K = 10, 8, 6, 4, 2
  el.slide37TableBody.innerHTML = "";
  data.results.forEach((item) => {
    const psnrText = item.psnr_is_infinite ? "∞ dB" : `${item.psnr_db.toFixed(2)} dB`;
    const dotsHtml = item.palette
      .map((p) => `<span class="mini-dot" style="background:${p.hex}" title="${p.hex} (${p.percentage}%)"></span>`)
      .join("");

    const card = document.createElement("article");
    card.className = "s37-card";
    card.title = t("slide37.cardInspectTitle", { k: item.k });
    card.innerHTML = `
      <div class="s37-img-wrap">
        <img src="${item.compressed_image}" alt="${t("slide37.colorsTitle", { k: toLocalizedDigits(item.k) })}" />
      </div>
      <div class="s37-body">
        <div class="s37-title-row">
          <span class="s37-title">${t("slide37.colorsTitle", { k: toLocalizedDigits(item.k) })}</span>
          <span class="mono-pill">${item.compression.compression_ratio.toFixed(2)}×</span>
        </div>
        <div class="s37-stats" dir="ltr">
          <span>PSNR: ${psnrText}</span>
          <span>MSE: ${item.mse.toFixed(1)}</span>
        </div>
        <div class="mini-dots">${dotsHtml}</div>
      </div>
    `;
    card.addEventListener("click", () => inspectSlide37Item(data, item));
    el.slide37Grid.appendChild(card);

    const tr = document.createElement("tr");
    tr.title = t("slide37.rowInspectTitle", { k: item.k });
    tr.innerHTML = `
      <td dir="ltr">K = ${item.k}</td>
      <td dir="ltr">${item.mse.toFixed(2)}</td>
      <td dir="ltr">${psnrText}</td>
      <td dir="ltr">${item.compression.compression_ratio.toFixed(2)}×</td>
      <td dir="ltr">${item.compression.space_saving_pct.toFixed(1)}%</td>
      <td dir="ltr">${item.execution_time_ms.toFixed(0)} ms</td>
    `;
    tr.addEventListener("click", () => inspectSlide37Item(data, item));
    el.slide37TableBody.appendChild(tr);
  });
}

function inspectSlide37Item(gridData, item) {
  const merged = {
    ...item,
    source_name: gridData.source_name,
    original_image: gridData.original_image,
  };
  state.currentResult = merged;
  el.kSlider.value = String(item.k);
  el.kValue.textContent = String(item.k);
  el.compressBtnText.textContent = t("sidebar.compressBtn", { k: item.k });
  renderStudioResult(merged);
  activateTab("studio");
}

function renderSlide37Chart(data) {
  if (typeof Chart === "undefined") return;
  const ordered = [...data.results].sort((a, b) => a.k - b.k);
  const labels = ordered.map((d) => `K=${d.k}`);
  const psnrValues = ordered.map((d) => (d.psnr_is_infinite ? 60 : d.psnr_db));
  const ratioValues = ordered.map((d) => d.compression.compression_ratio);

  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const textColor = isDark ? "#cbd5e1" : "#334155";
  const gridColor = isDark ? "rgba(148,163,184,0.14)" : "rgba(15,23,42,0.08)";
  const uiFont = state.lang === "fa" ? "Vazirmatn, Inter, sans-serif" : "Inter, sans-serif";

  if (state.chart) state.chart.destroy();
  state.chart = new Chart(el.psnrChart, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: t("slide37.chartPsnrLabel"),
          data: psnrValues,
          borderColor: "#f59e0b",
          backgroundColor: "rgba(245, 158, 11, 0.2)",
          tension: 0.32,
          fill: true,
          yAxisID: "y",
          pointRadius: 5,
          pointHoverRadius: 7,
        },
        {
          label: t("slide37.chartRatioLabel"),
          data: ratioValues,
          borderColor: "#6366f1",
          backgroundColor: "rgba(99, 102, 241, 0.16)",
          tension: 0.32,
          borderDash: [5, 4],
          yAxisID: "y1",
          pointRadius: 5,
          pointHoverRadius: 7,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          rtl: state.lang === "fa",
          labels: { color: textColor, font: { family: uiFont } },
        },
        tooltip: {
          rtl: state.lang === "fa",
          titleFont: { family: uiFont },
          bodyFont: { family: uiFont },
        },
      },
      scales: {
        x: {
          ticks: { color: textColor, font: { family: "JetBrains Mono" } },
          grid: { color: gridColor },
        },
        y: {
          position: "left",
          title: { display: true, text: t("slide37.chartPsnrLabel"), color: "#f59e0b", font: { family: uiFont } },
          ticks: { color: textColor, font: { family: "JetBrains Mono" } },
          grid: { color: gridColor },
        },
        y1: {
          position: "right",
          title: { display: true, text: t("slide37.chartRatioAxis"), color: "#6366f1", font: { family: uiFont } },
          ticks: { color: textColor, font: { family: "JetBrains Mono" } },
          grid: { drawOnChartArea: false },
        },
      },
    },
  });
}

/* ---------- Boot ---------- */
document.addEventListener("DOMContentLoaded", async () => {
  cacheElements();
  initTheme();
  initLanguage();
  initTabs();
  initControls();
  initCompareSlider();
  await loadSamples();
  // Auto-run initial K=8 preview so the studio opens with a live visual result.
  if (state.selectedSample) {
    runCompress();
  }
});
