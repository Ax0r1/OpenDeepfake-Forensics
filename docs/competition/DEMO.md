# Competition demo package — OpenDeepfake Forensics v1.1.0

A reproducible, fully local demo for judges and reviewers: one command
generates sample media on your own machine and analyses an image, an
audio file and a video through the real CLI. The same samples then
exercise the REST API and the dashboard. No cloud account, no media
upload, no API key and no download are required.

> **Honesty first.** The generated samples are synthetic fixtures built
> to exercise the pipeline — they are not real deepfakes, and their
> scores are not an accuracy claim. A score is probabilistic evidence,
> never definitive proof. See [Honest limits](#honest-limits) below and
> [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) for what has actually
> been measured.

## 1. One-command demo (CLI)

Prerequisites: Python 3.11+, `ffmpeg`/`ffprobe` on `PATH`, and the core
dependencies (`numpy`, `Pillow`). From the repository root:

```bash
./scripts/demo.sh
```

That is the whole demo. It:

1. Generates deterministic synthetic samples locally (seed 42) in
   `artifacts/demo/samples/`:
   - `sample_image.jpg` — gradient + noise with one spliced patch whose
     noise level differs sharply from its surroundings;
   - `sample_audio.wav` — 3 s amplitude-modulated harmonic tone,
     16 kHz mono WAV;
   - `sample_video.mp4` — 3 s ffmpeg test pattern with a 220 Hz tone.
2. Runs the real CLI analyser on each file and writes
   `artifacts/demo/reports/{image,audio,video}_report.json`, plus an
   image `heatmap.png` and a `video_report.pdf`.
3. Validates the three reports (media type, assessment category,
   module set, SHA-256 hash, disclaimer, PDF signature) and prints a
   summary. It exits non-zero if anything is missing or inconsistent.

Expected output (observed 2026-12-29, Linux, Python 3.12; small
variations are possible with other ffmpeg builds):

```text
== 1/3 Generating synthetic sample media locally in .../artifacts/demo/samples ==
  .../sample_image.jpg (21750 bytes)
  .../sample_audio.wav (96044 bytes)
  .../sample_video.mp4 (41915 bytes)
== 2/3 Running CLI analysis (image / audio / video) ==
  image  -> .../reports/image_report.json (+ heatmap.png)
  audio  -> .../reports/audio_report.json
  video  -> .../reports/video_report.json (+ video_report.pdf)
== 3/3 Validating reports and printing summary ==
  image  assessment=POTENTIALLY_MANIPULATED    fusion_score=1.000 weighted=0.637 image=0.637
  audio  assessment=POTENTIALLY_MANIPULATED    fusion_score=1.000 weighted=1.000 audio=1.000
  video  assessment=POTENTIALLY_MANIPULATED    fusion_score=1.000 weighted=0.832 audio=1.000,audio_visual=0.487,video=0.830
demo-ok: image/audio/video analysed locally; reports validated.
```

Reading this correctly: these fixtures are deliberately synthetic, so
high manipulation-evidence scores are expected — this proves the
pipeline runs end to end, not that the system detects real deepfakes
with any particular accuracy. The calibrated fusion score saturates
at 1.000 on these fixtures; the per-module and weighted scores beside
it are the more informative numbers, and every report carries its
module evidence, provenance status, uncertainty and limitations.
Always inspect those fields — never quote one number alone.

Options: `./scripts/demo.sh OUTPUT_DIR` writes elsewhere;
`PYTHON=/path/to/python ./scripts/demo.sh` selects an interpreter.
The script works from a source checkout without installation
(it sets `PYTHONPATH=src`); with the package installed, the manual
equivalents are:

```bash
pip install -e .
opendeepfake analyze image artifacts/demo/samples/sample_image.jpg --heatmap-dir artifacts/demo/reports
opendeepfake analyze audio artifacts/demo/samples/sample_audio.wav
opendeepfake analyze video artifacts/demo/samples/sample_video.mp4 --fps 1 --pdf report.pdf
opendeepfake models list
opendeepfake system
```

The `analyze` kind must match the file: `analyze image voice.wav`
fails with exit code 2 and tells you the correct kind, instead of
silently analysing it as something else. Use `analyze media FILE` to
auto-detect.

## 2. REST API demo

```bash
pip install -e .[api]
opendeepfake serve --host 127.0.0.1 --port 8000
# equivalent ASGI entry point:
uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, using the samples from step 1:

```bash
curl -s localhost:8000/api/v1/health
# {"status":"ok","version":"1.1.0","service":"opendeepfake-forensics"}

curl -s -F file=@artifacts/demo/samples/sample_image.jpg \
  localhost:8000/api/v1/analyze/image
# {"job_id":"job-...","status":"queued","kind":"image"}   (HTTP 202)

curl -s localhost:8000/api/v1/jobs/<job_id>          # poll until "completed"
curl -s localhost:8000/api/v1/reports/<analysis_id>  # full JSON report
curl -s "localhost:8000/api/v1/reports/<analysis_id>/download?format=pdf" -o report.pdf
curl -s localhost:8000/api/v1/models
curl -s -X DELETE localhost:8000/api/v1/jobs/<job_id>
```

`/api/v1/analyze/audio` and `/api/v1/analyze/video` work the same way;
`/api/v1/analyze` auto-detects the kind. Uploads are validated before
queueing: a kind mismatch, an unsupported extension, an empty file or
an extension/magic-byte mismatch returns HTTP 400 immediately rather
than a job that fails later. For a hosted deployment set
`ODF_API_KEY`; every endpoint except `/api/v1/health` then requires
the `X-API-Key` header, and jobs/reports are visible only to their
owner. Jobs persist in SQLite (`ODF_DB_PATH`, default
`opendeepfake.db`). Interactive API docs: `localhost:8000/docs`.

## 3. Dashboard demo

```bash
pip install -e .[dashboard]
streamlit run app/dashboard/app.py
# open http://localhost:8501
```

Suggested walkthrough with the generated samples:

1. **Overview** — version, and every model with its honest status
   (diagnostic signal vs. trained model vs. `CHECKPOINT_MISSING`).
2. **Image Analysis** — upload `sample_image.jpg`, click **Analyze**:
   assessment, fusion detail, per-module evidence, suspicious-region
   heatmap, provenance, JSON/PDF download.
3. **Audio Analysis** / **Video Analysis** — same flow with
   `sample_audio.wav` / `sample_video.mp4` (video also shows the
   audio and audio-visual modules).
4. **Model Registry**, **Hardware and Resource Monitoring**,
   **System Health** — registry and local hardware state; core
   analysis works with no provider key and keys are never shown.
5. **Benchmark Results** — upload `{"scores":[...],"labels":[...]}`
   JSON to compute metrics on your own supplied scores only.

There are 16 pages; every page shows real registry/service state or
an honest empty state — no mock results.

## 4. Five-minute judge script

1. (30 s) `./scripts/demo.sh` — local generation + three analyses +
   report validation, no network.
2. (60 s) Open `image_report.json`: module evidence, heatmap,
   provenance (absence of C2PA is reported independently and is
   **not** treated as manipulation), uncertainty, limitations,
   disclaimer.
3. (60 s) API: health → upload video → poll job → report → PDF.
4. (60 s) Dashboard: upload the image, show heatmap and model
   registry statuses.
5. (60 s) Honest limits (below) and what a licensed-data training /
   sealed benchmark would still require. `INCONCLUSIVE` is an honest
   answer when evidence is weak or contradictory.

## 5. Verification

```bash
./scripts/demo.sh
python3 -m unittest discover -s tests        # core suite
pip install -e .[api,dashboard,dev]
python3 -m pytest tests/test_demo_package.py # demo/API/dashboard regressions
```

`tests/test_demo_package.py` runs `demo.sh` into a temporary
directory, checks CLI/API kind enforcement and upload validation,
drives the API through submit → poll → report → PDF → delete with
FastAPI's `TestClient`, and drives the dashboard (all 16 pages plus
image upload) with Streamlit's `AppTest`. Optional-stack tests skip
with an explicit reason when FastAPI/Streamlit are not installed.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `error: ffmpeg and ffprobe are required` | Install ffmpeg; video/audio decoding needs it |
| `FastAPI stack not installed: pip install -e .[api]` | Install the `api` extra (exit code 2, no traceback) |
| HTTP 400 on upload | Kind mismatch or invalid file — use the matching `/analyze/<kind>` endpoint or `/analyze` |
| HTTP 401 | `ODF_API_KEY` is set; send the `X-API-Key` header |
| Job stays `queued` | Poll `GET /api/v1/jobs/<job_id>`; analysis is asynchronous |
| Port already in use | `opendeepfake serve --port 8001` / `streamlit run ... --server.port 8502` |
| Dashboard page empty | Honest empty state (e.g. no jobs yet) — run an analysis first |

## Honest limits

- The demo samples are synthetic fixtures; their scores demonstrate
  the pipeline only and must not be quoted as detection accuracy.
- Image/video signals are diagnostic DSP evidence, not trained
  classifiers. The audio score is a small trained model with measured
  limits documented in [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md);
  no image/video or full official-eval accuracy is claimed.
- Learned fusion is trained and calibrated on in-repo synthetic
  fixtures; its calibrated score can saturate (see the demo output).
  Retrain on licensed data before operational use.
- Pretrained adapters (Xception, EfficientNet, ViT, AASIST, …)
  require operator-supplied licensed checkpoints and report
  `CHECKPOINT_MISSING` instead of fabricating a score.
- C2PA support detects credential markers; full cryptographic
  validation requires `c2pa-python` plus a trust list.
- Compression, resizing, codecs, language/accent, dubbing and scene
  cuts affect every module. Human forensic review is required.

---

# حزمة العرض التنافسي — OpenDeepfake Forensics الإصدار 1.1.0

عرض قابل لإعادة الإنتاج ويعمل محليًا بالكامل أمام لجان التحكيم
والمراجعين: أمر واحد يولّد وسائط تجريبية على جهازك ويحلّل صورة
وملفًا صوتيًا ومقطع فيديو عبر واجهة سطر الأوامر الحقيقية. ثم تُستخدم
العينات نفسها لاختبار واجهة برمجة التطبيقات (REST API) ولوحة
المتابعة. لا حاجة إلى حساب سحابي أو رفع وسائط أو مفتاح API أو أي
تنزيل.

> **الصدق أولًا.** العينات المولّدة تركيبية صُنعت لتشغيل خط
> المعالجة — وليست تزييفًا عميقًا حقيقيًا، ودرجاتها ليست ادعاءً
> بالدقة. الدرجة دليل احتمالي، وليست إثباتًا قاطعًا أبدًا. راجع
> [الحدود الصادقة](#الحدود-الصادقة) أدناه وملف
> [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) لمعرفة ما تم قياسه
> فعليًا.

## ١. العرض بأمر واحد (واجهة سطر الأوامر)

المتطلبات: Python 3.11 أو أحدث، و`ffmpeg`/`ffprobe` في `PATH`،
والاعتماديات الأساسية (`numpy` و`Pillow`). من جذر المستودع:

```bash
./scripts/demo.sh
```

هذا هو العرض كاملًا. يقوم بما يلي:

1. يولّد عينات تركيبية حتمية محليًا (بذرة 42) في
   `artifacts/demo/samples/`:
   - `sample_image.jpg` — تدرّج وضوضاء مع رقعة ملصقة يختلف مستوى
     ضوضائها بشدة عن محيطها؛
   - `sample_audio.wav` — نغمة توافقية معدّلة السعة مدتها 3 ثوانٍ،
     16 كيلوهرتز أحادي القناة؛
   - `sample_video.mp4` — نمط اختبار من ffmpeg مدته 3 ثوانٍ مع نغمة
     220 هرتز.
2. يشغّل محلّل سطر الأوامر الحقيقي على كل ملف ويكتب
   `artifacts/demo/reports/{image,audio,video}_report.json` إضافة إلى
   خريطة حرارية `heatmap.png` وتقرير `video_report.pdf`.
3. يتحقق من صحة التقارير الثلاثة (نوع الوسائط، فئة التقييم،
   الوحدات، بصمة SHA-256، إخلاء المسؤولية، توقيع PDF) ويطبع
   ملخصًا، ويخرج برمز خطأ إذا نقص شيء أو تناقض.

قراءة النتيجة بصورة صحيحة: هذه العينات تركيبية عمدًا، لذا يُتوقع أن
تكون درجات أدلة التلاعب مرتفعة — وهذا يثبت أن خط المعالجة يعمل من
البداية إلى النهاية، لا أن النظام يكشف التزييف الحقيقي بدقة معينة.
درجة الدمج المعايَرة تتشبع عند 1.000 على هذه العينات؛ والدرجات
الأكثر فائدة هي درجات كل وحدة والدرجة الموزونة بجانبها، وكل تقرير
يحمل أدلة وحداته وحالة المصدر وعدم اليقين والقيود. افحص تلك الحقول
دائمًا ولا تقتبس رقمًا واحدًا وحده.

خيارات: `./scripts/demo.sh OUTPUT_DIR` للكتابة في مجلد آخر، و
`PYTHON=/path/to/python ./scripts/demo.sh` لاختيار المفسّر. يعمل
البرنامج من نسخة المصدر دون تثبيت (يضبط `PYTHONPATH=src`)، وبعد
التثبيت تكون الأوامر المكافئة:

```bash
pip install -e .
opendeepfake analyze image artifacts/demo/samples/sample_image.jpg --heatmap-dir artifacts/demo/reports
opendeepfake analyze audio artifacts/demo/samples/sample_audio.wav
opendeepfake analyze video artifacts/demo/samples/sample_video.mp4 --fps 1 --pdf report.pdf
opendeepfake models list
opendeepfake system
```

يجب أن يطابق نوع التحليل الملف: فالأمر `analyze image voice.wav`
يفشل برمز خروج 2 ويخبرك بالنوع الصحيح، بدل تحليله بصمت على أنه شيء
آخر. استخدم `analyze media FILE` للكشف التلقائي عن النوع.

## ٢. عرض واجهة برمجة التطبيقات (REST API)

```bash
pip install -e .[api]
opendeepfake serve --host 127.0.0.1 --port 8000
# نقطة دخول ASGI المكافئة:
uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

في طرفية ثانية، وباستخدام عينات الخطوة الأولى:

```bash
curl -s localhost:8000/api/v1/health
curl -s -F file=@artifacts/demo/samples/sample_image.jpg \
  localhost:8000/api/v1/analyze/image
# {"job_id":"job-...","status":"queued","kind":"image"}   (HTTP 202)
curl -s localhost:8000/api/v1/jobs/<job_id>          # تابع حتى "completed"
curl -s localhost:8000/api/v1/reports/<analysis_id>  # التقرير الكامل JSON
curl -s "localhost:8000/api/v1/reports/<analysis_id>/download?format=pdf" -o report.pdf
curl -s localhost:8000/api/v1/models
curl -s -X DELETE localhost:8000/api/v1/jobs/<job_id>
```

تعمل `/api/v1/analyze/audio` و`/api/v1/analyze/video` بالطريقة نفسها،
وتكشف `/api/v1/analyze` النوع تلقائيًا. تُفحص الملفات المرفوعة قبل
إدراجها في قائمة الانتظار: عدم تطابق النوع أو امتداد غير مدعوم أو
ملف فارغ أو تعارض الامتداد مع البصمة الثنائية يعيد HTTP 400 فورًا
بدل مهمة تفشل لاحقًا. عند الاستضافة اضبط `ODF_API_KEY`؛ عندها تتطلب
كل النقاط عدا `/api/v1/health` ترويسة `X-API-Key`، ولا تظهر
المهام والتقارير إلا لمالكها. تُحفظ المهام في SQLite
(`ODF_DB_PATH`، والافتراضي `opendeepfake.db`). التوثيق التفاعلي:
`localhost:8000/docs`.

## ٣. عرض لوحة المتابعة

```bash
pip install -e .[dashboard]
streamlit run app/dashboard/app.py
# افتح http://localhost:8501
```

جولة مقترحة بالعينات المولّدة:

1. **Overview** — الإصدار، وكل نموذج بحالته الصادقة (إشارة تشخيصية
   أم نموذج مدرّب أم `CHECKPOINT_MISSING`).
2. **Image Analysis** — ارفع `sample_image.jpg` واضغط **Analyze**:
   التقييم وتفاصيل الدمج وأدلة كل وحدة والخريطة الحرارية للمناطق
   المشبوهة والمصدر وتنزيل JSON/PDF.
3. **Audio Analysis** / **Video Analysis** — التدفق نفسه مع
   `sample_audio.wav` / `sample_video.mp4` (يعرض الفيديو أيضًا وحدتي
   الصوت والصوت-الصورة).
4. **Model Registry** و**Hardware and Resource Monitoring**
   و**System Health** — حالة السجل والعتاد المحلي؛ يعمل التحليل
   الأساسي دون أي مفتاح مزوّد ولا تُعرض المفاتيح أبدًا.
5. **Benchmark Results** — ارفع JSON بصيغة
   `{"scores":[...],"labels":[...]}` لحساب مقاييس على درجاتك
   المقدَّمة فقط.

توجد 16 صفحة؛ وكل صفحة تعرض حالة حقيقية من السجل/الخدمة أو حالة
فراغ صادقة — دون أي نتائج وهمية.

## ٤. سيناريو عرض من خمس دقائق أمام اللجنة

1. (30 ثانية) `./scripts/demo.sh` — توليد محلي وثلاثة تحليلات
   والتحقق من التقارير، دون شبكة.
2. (60 ثانية) افتح `image_report.json`: أدلة الوحدات والخريطة
   الحرارية والمصدر (غياب C2PA يُبلَّغ مستقلًا ولا يُعدّ تلاعبًا)
   وعدم اليقين والقيود وإخلاء المسؤولية.
3. (60 ثانية) الواجهة البرمجية: الصحة ← رفع فيديو ← متابعة المهمة
   ← التقرير ← PDF.
4. (60 ثانية) لوحة المتابعة: ارفع الصورة واعرض الخريطة الحرارية
   وحالات سجل النماذج.
5. (60 ثانية) الحدود الصادقة أدناه، وما يتطلبه التدريب على بيانات
   مرخّصة والقياس على مجموعة مغلقة. `INCONCLUSIVE` إجابة صادقة عند
   ضعف الأدلة أو تعارضها.

## ٥. التحقق

```bash
./scripts/demo.sh
python3 -m unittest discover -s tests        # مجموعة الاختبارات الأساسية
pip install -e .[api,dashboard,dev]
python3 -m pytest tests/test_demo_package.py # اختبارات العرض/الواجهة/اللوحة
```

يشغّل `tests/test_demo_package.py` برنامج `demo.sh` في مجلد مؤقت،
ويتحقق من فرض نوع الوسائط في سطر الأوامر والواجهة البرمجية ومن فحص
الرفع، ويقود الواجهة عبر الإرسال ← المتابعة ← التقرير ← PDF ←
الحذف بأداة `TestClient` من FastAPI، ويقود لوحة المتابعة (الصفحات
الست عشرة ورفع صورة) بأداة `AppTest` من Streamlit. تُتخطى اختبارات
الحزم الاختيارية بسبب صريح عند غياب FastAPI/Streamlit.

## استكشاف الأخطاء

| العرض | الحل |
|---|---|
| `error: ffmpeg and ffprobe are required` | ثبّت ffmpeg؛ فكّ ترميز الفيديو/الصوت يحتاجه |
| `FastAPI stack not installed: pip install -e .[api]` | ثبّت إضافة `api` (رمز خروج 2 دون تتبّع خطأ) |
| HTTP 400 عند الرفع | عدم تطابق النوع أو ملف غير صالح — استخدم نقطة `/analyze/<kind>` المطابقة أو `/analyze` |
| HTTP 401 | `ODF_API_KEY` مضبوط؛ أرسل ترويسة `X-API-Key` |
| المهمة تبقى `queued` | تابع `GET /api/v1/jobs/<job_id>`؛ التحليل غير متزامن |
| المنفذ مستخدم | `opendeepfake serve --port 8001` / `streamlit run ... --server.port 8502` |
| صفحة اللوحة فارغة | حالة فراغ صادقة (لا مهام بعد مثلًا) — شغّل تحليلًا أولًا |

## الحدود الصادقة

- عينات العرض تركيبية؛ درجاتها توضح خط المعالجة فقط ويجب ألا
  تُقتبس بوصفها دقة كشف.
- إشارات الصورة/الفيديو أدلة DSP تشخيصية، وليست مصنّفات مدرّبة.
  درجة الصوت نموذج صغير مدرّب بحدود مقاسة موثقة في
  [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md)؛ ولا يُدّعى أي دقة
  للصورة/الفيديو أو للتقييم الرسمي الكامل.
- دمج التعلّم مدرّب ومعايَر على عينات تركيبية داخل المستودع؛ وقد
  تتشبع درجته المعايَرة (انظر مخرجات العرض). أعد التدريب على بيانات
  مرخّصة قبل أي استخدام تشغيلي.
- المحوّلات المدرّبة مسبقًا (Xception وEfficientNet وViT وAASIST
  وغيرها) تتطلب نقاط حفظ مرخّصة يقدّمها المشغّل، وتبلّغ
  `CHECKPOINT_MISSING` بدل اختلاق درجة.
- دعم C2PA يكشف علامات الاعتماد؛ والتحقق التشفيري الكامل يتطلب
  `c2pa-python` وقائمة ثقة.
- الضغط وتغيير الحجم والترميز واللغة/اللهجة والدبلجة وقطع المشاهد
  تؤثر في كل وحدة. المراجعة الجنائية البشرية مطلوبة.
