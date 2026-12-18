# ابدأ من هنا — نشر مشروع التعرف على الأرقام في 3 خطوات بسيطة

تم تجهيز هذه النسخة باستخدام **TensorFlow Lite (`tflite-runtime`)** بدل `tensorflow-cpu` الثقيل، لكي يعمل الموقع بسرعة على خطة **Render** المجانية (512MB RAM) بدون أخطاء ذاكرة.

---

## الخطوة 1: استخرج ملف الموديل `digit_cnn.tflite`
1. افتح الموقع: https://colab.research.google.com/
2. اضغط **File → Upload notebook** وارفع الملف **`train_and_convert_colab.ipynb`**.
3. من القائمة العلوية اضغط **Runtime → Run all**.
4. انتظر دقيقة واحدة؛ سيتحمّل عندك تلقائياً ملف اسمه **`digit_cnn.tflite`**.
5. ضع ملف `digit_cnn.tflite` داخل نفس المجلد مع `app.py`.

---

## الخطوة 2: ارفع الملفات على GitHub
1. افتح https://github.com/ وسجّل دخول (أو اعمل حساب جديد مجاني).
2. اضغط علامة **+** بالأعلى ثم **New repository**.
3. اكتب أي اسم مثل `handwritten-digit-cnn`، واجعله **Public**، واضغط **Create repository**.
4. اضغط **uploading an existing file**.
5. اسحب كل الملفات الموجودة في المجلد **مع ملف `digit_cnn.tflite`** (وليس الملف المضغوط)، ثم اضغط **Commit changes**.
   - تأكد أن مجلدي `templates` و`static` ظاهرين أيضاً بجانب `app.py`.

---

## الخطوة 3: انشر الموقع على Render
1. افتح https://render.com/ وسجّل دخول باستخدام حساب **GitHub**.
2. اضغط **New → Web Service** واختر الـ repository الذي أنشأته.
3. تأكد من الإعدادات:
   - **Plan:** Free
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn --workers 1 --threads 2 --timeout 120 app:app`
   - **Environment Variable:** `PYTHON_VERSION` = `3.10.14`
4. اضغط **Create Web Service** وانتظر بضع دقائق حتى تظهر كلمة **Live**.
5. افتح رابط `onrender.com` الذي سيظهر لك وجرّب رفع صورة رقم مكتوب بخط اليد.

**ملاحظة للمناقشة:** الخطة المجانية على Render تدخل في وضع السكون بعد 15 دقيقة بدون استخدام، لذلك افتح الرابط قبل المناقشة بدقيقتين ليعمل فوراً.
