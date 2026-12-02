# แมลงวันอ่านภาษาไทยได้ไหม? (Thai FlyVec)

[![CI](https://github.com/duckxy166/thai-flyvec/actions/workflows/ci.yml/badge.svg)](https://github.com/duckxy166/thai-flyvec/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

![ภาพรวมของ Thai FlyVec: ข้อความภาษาไทยถูกตัดคำ สร้างหน้าต่างบริบท 40,000 มิติ ส่งเข้าเซลล์ Kenyon 400 เซลล์ แล้วได้รหัสไบนารี 400 บิตของแต่ละคำ](docs/images/hero.png)

**Can a Fruit Fly Read Thai? Sparse Binary Word Embeddings for Thai Inspired by the Fruit Fly Brain**

Thai FlyVec เป็นโครงงานโอเพนซอร์สที่นำ FlyVec (Liang et al., ICLR 2021) มาเทรนกับภาษาไทยเป็นครั้งแรก FlyVec แทนแต่ละคำด้วยรหัสไบนารีขนาด 400 บิต ซึ่งมีบิตที่เป็น 1 เพียง k บิต แทนเวกเตอร์ทศนิยม 300 มิติแบบ word2vec จึงใช้หน่วยความจำน้อยกว่ามาก และวัดความคล้ายของคำได้ด้วยการนับบิตที่ซ้อนกัน

โครงงานนี้เปรียบเทียบ FlyVec กับ word2vec, GloVe และ fastText โดยใช้คลังข้อความ ผลการตัดคำ คลังศัพท์ และชุดทดสอบชุดเดียวกันทั้งหมด เพื่อให้การเปรียบเทียบเป็นธรรม

จัดทำเป็นโครงงานรายวิชา คพ.374 การประมวลภาษาธรรมชาติ (CS374) ภาคการศึกษาที่ 1/2569

## ไฟล์ส่งงาน CS374

| ไฟล์ | เนื้อหา |
|---|---|
| [รายงานฉบับย่อ (PDF, 4 หน้า)](docs/report-short.pdf) | ชื่อหัวข้อ, สมาชิก, Introduction, Method (workflow เทียบงานเดิม), Results, Conclusion and Discussion สร้างจาก [`docs/report-short.md`](docs/report-short.md) ด้วย `python scripts/build_report.py` |
| [สไลด์ (PDF)](docs/slides/slides.pdf) | สไลด์นำเสนอฉบับพิมพ์ สร้างด้วย `python scripts/export_pdf.py docs/slides/index.html docs/slides/slides.pdf` |
| [ผลวิเคราะห์ว่า FlyVec เก่งอะไร](results/analysis/summary.md) | คำหายาก, ข้อความที่มีคำนอกคลังศัพท์ และการจัดหมวดข่าว prachathai-67k (D11) |

## บทความงานประชุมวิชาการ

บทความภาษาอังกฤษตามเทมเพลตนำเสนอแบบ oral ของงานประชุม (ร่างสำหรับส่งอาจารย์ที่ปรึกษาตรวจ ยังต้องเติมคณะ/ภาควิชาและชื่อการประชุมในหัวกระดาษ)

| ไฟล์ | เนื้อหา |
|---|---|
| [บทความ (DOCX)](docs/paper/thai-flyvec-paper.docx) และ [ตัวอย่าง PDF](docs/paper/thai-flyvec-paper.pdf) | 8 หน้า: Introduction, Methodology, Results (ความคล้ายของคำพร้อมผลทดสอบนัยสำคัญ, time complexity, exploratory data analysis), Discussion and Conclusion สร้างจาก [`docs/paper/paper.md`](docs/paper/paper.md) ด้วย `python scripts/build_paper.py --pdf` |
| [ผลทดสอบนัยสำคัญ](results/significance/summary.md) | FlyVec เทียบกับ word2vec ไบนารี, word2vec, GloVe และ fastText ด้วย multi-bootstrap และ Holm (D12) |
| [เวลาเทรนและเวลาตอนใช้งาน](results/timing/summary.md) | ทุกโมเดลด้วย thread เดียวบนเครื่องเดียวกัน (D13) |

## ลองเล่นบนเว็บ

เปิดในเบราว์เซอร์ได้ทันที ไม่ต้องติดตั้งอะไร (คำนวณในเบราว์เซอร์จากโมเดลที่เทรนแล้ว)

| หน้า | ทำอะไรได้ |
|---|---|
| [คุยกับแมลงวัน](https://duckxy166.github.io/thai-flyvec/docs/demo/) | พิมพ์ข้อความ แล้วดูคำที่เซลล์ของแมลงวันนึกถึง และประโยคที่ต่อคำทีละคำ |
| [เทียบคำ FlyVec กับ word2vec](https://duckxy166.github.io/thai-flyvec/docs/demo/words.html) | พิมพ์คำ แล้วดูคำใกล้เคียงของสองโมเดล และหลอดไฟ 400 เซลล์ |
| [แมลงวันอ่าน 10 ล้าน กับ 71 ล้านโทเคน](https://duckxy166.github.io/thai-flyvec/docs/demo/compare.html) | เทียบแมลงวันที่อ่าน Wikipedia ไทยต่างกัน 7 เท่า ทั้งคะแนนสอบและคำใกล้เคียง |
| [สไลด์นำเสนอ](https://duckxy166.github.io/thai-flyvec/docs/slides/) | สไลด์ 24 หน้า แบ่งตามหัวข้อรายงาน (Introduction, Method, Results, Conclusion and Discussion) กดลูกศรหรือปัดเพื่อเปลี่ยนหน้า กด N เพื่อดูโน้ตผู้พูด |

รายละเอียดและข้อจำกัดของแต่ละหน้าอยู่ใน [`docs/demo/README.md`](docs/demo/README.md)

## สารบัญ

- [บทความงานประชุมวิชาการ](#บทความงานประชุมวิชาการ)
- [ลองเล่นบนเว็บ](#ลองเล่นบนเว็บ)
- [หลักการทำงาน](#หลักการทำงาน)
- [คำถามวิจัย](#คำถามวิจัย)
- [ผลการทดลอง](#ผลการทดลอง)
- [การติดตั้ง](#การติดตั้ง)
- [การใช้งาน](#การใช้งาน)
- [การประเมินผล](#การประเมินผล)
- [โครงสร้าง repository](#โครงสร้าง-repository)
- [ข้อมูลและสัญญาอนุญาตของข้อมูล](#ข้อมูลและสัญญาอนุญาตของข้อมูล)
- [การมีส่วนร่วม](#การมีส่วนร่วม)
- [การอ้างอิง](#การอ้างอิง)
- [สัญญาอนุญาต](#สัญญาอนุญาต)

## หลักการทำงาน

FlyVec เลียนแบบวงจรรับกลิ่นของแมลงวันผลไม้ ซึ่งแปลงกลิ่นแต่ละกลิ่นให้เป็นรหัสที่มีเซลล์ทำงานเพียงไม่กี่เซลล์ กลิ่นที่คล้ายกันจะได้รหัสที่คล้ายกัน โครงงานนี้ใช้หลักการเดียวกันกับข้อความภาษาไทย 4 ขั้นตอน ดังนี้

1. **เตรียมข้อความ** ล้าง markup ของ Wikipedia ตัดประโยค และตัดคำด้วย PyThaiNLP (newmm) จากนั้นเลือกคำที่พบบ่อยที่สุด 20,000 คำเป็นคลังศัพท์
2. **สร้างหน้าต่างบริบท** ทุกตำแหน่งในประโยคจะสร้างหน้าต่างขนาด w คำ คำตรงกลางเป็นคำเป้าหมาย คำรอบข้างเป็นบริบท แต่ละหน้าต่างแทนด้วยเวกเตอร์ 0/1 ขนาด 40,000 มิติ (บริบท 20,000 มิติ และคำเป้าหมาย 20,000 มิติ)
3. **เรียนรู้แบบผู้ชนะได้ทั้งหมด (winner-take-all)** เซลล์ Kenyon 400 เซลล์รับ input เดียวกัน เฉพาะเซลล์ที่ถูกกระตุ้นสูงสุดจะถูกปรับน้ำหนักเข้าหา input นั้น โดยถ่วงด้วยส่วนกลับของความถี่คำ วิธีนี้ไม่ใช้ backpropagation
4. **สร้างรหัสของคำ** ป้อนเฉพาะส่วนของคำเป้าหมาย แล้วกำหนดให้ k เซลล์ที่ถูกกระตุ้นสูงสุดเป็น 1 ได้รหัสไบนารีขนาด 400 บิต ค่า k เปลี่ยนได้โดยไม่ต้องเทรนใหม่

การตัดสินใจเชิงออกแบบที่มีผลต่อการทดลองทั้งหมดบันทึกไว้ใน [docs/decisions.md](docs/decisions.md)

## คำถามวิจัย

1. FlyVec ที่เทรนจากคลังข้อความภาษาไทย ได้คะแนนความคล้ายคลึงของคำใกล้เคียง word2vec และ fastText เพียงใด
2. เมื่อนำไปใช้จำแนกความรู้สึกของข้อความภาษาไทย ความแม่นยำลดลงเท่าใด เมื่อเทียบกับหน่วยความจำและเวลาเทรนที่ประหยัดได้
3. ความยาว hash (k) ค่าใดเหมาะสมกับภาษาไทย

## ผลการทดลอง

ผลด้านล่างเป็นค่าเฉลี่ย ± ส่วนเบี่ยงเบนมาตรฐานของ 3 seed ที่หน้าต่าง w = 11 ทดลองครบ w = 5, 11, 15 และ k = 4, 8, 16, 32, 64 ใช้ learning rate 0.3 ซึ่งปรับบนคลังข้อความจริงแล้ว (ดู [docs/decisions.md](docs/decisions.md) D10 ส่วนผลเดิมที่ 1.0 เก็บไว้ใน `results/archive/lr1.0/`) รายละเอียดการวิเคราะห์ทั้งหมดอยู่ใน **[รายงานโครงงาน (docs/report.md)](docs/report.md)**

| โมเดล | ρ TH-SimLex-999 | ρ TH-WordSim-353 | macro-F1 wisesight | ขนาดตอนใช้งาน | เวลาเทรน |
|---|---:|---:|---:|---:|---:|
| FlyVec (k = 8) | 0.392 ± 0.032 | 0.430 ± 0.014 | 0.414 ± 0.006 | 0.95 MB | 6.8 นาที |
| FlyVec (k = 32) | 0.361 ± 0.022 | 0.439 ± 0.017 | 0.422 ± 0.006 | 0.95 MB | 6.8 นาที |
| word2vec ไบนารี (k = 8) | 0.352 ± 0.015 | 0.287 ± 0.033 | 0.410 ± 0.009 | 0.72 MB | 2.1 นาที |
| word2vec ไบนารี (k = 32) | 0.455 ± 0.030 | 0.496 ± 0.010 | 0.412 ± 0.018 | 0.72 MB | 2.1 นาที |
| word2vec (300 มิติ) | 0.513 ± 0.002 | 0.590 ± 0.005 | 0.425 ± 0.003 | 23.6 MB | 2.1 นาที |
| fastText (300 มิติ) | 0.548 ± 0.001 | 0.652 ± 0.005 | 0.424 ± 0.003 | 252.5 MB | 4.1 นาที |

<img src="results/figures/vs_k_th-simlex-999.png" alt="ค่า Spearman ρ บน TH-SimLex-999 เทียบกับความยาว hash k ของ FlyVec และ word2vec แบบไบนารี พร้อมแถบส่วนเบี่ยงเบนมาตรฐาน โดยมี word2vec และ fastText 300 มิติเป็นเส้นอ้างอิง" width="520">

สรุปคำตอบของคำถามวิจัย

1. **ความคล้ายของคำ** ที่ w = 11 ค่า ρ ที่ดีที่สุดของ FlyVec คิดเป็นราว 76% ของ word2vec บน SimLex (k = 8) และ 74% บน WordSim (k = 32) ค่าสูงสุดคือราว 84–86% ที่ w = 5 FlyVec ดีกว่า word2vec แบบไบนารีเมื่อรหัสสั้น (k ≤ 8) แต่ต่ำกว่าเมื่อ k ≥ 16–32 คำใกล้เคียงของหลายคำสอดคล้องกับหัวข้อ เช่น "ฟุตบอล" ใกล้กับ "สโมสร" "ทีม" และ "ลีก"
2. **การจำแนกความรู้สึก** macro-F1 ต่างจาก word2vec ไม่เกิน 0.006 เมื่อ k ≥ 16 ซึ่งอยู่ภายในส่วนเบี่ยงเบนมาตรฐาน ขณะที่รหัสเล็กกว่า 24.8 เท่า เวลาเทรนของการ implement ด้วย NumPy บน CPU คอร์เดียวนานกว่า word2vec ของ gensim 1.7–4.6 เท่า
3. **ความยาว hash** k = 16–32 ให้ผลดีที่สุดโดยรวม ส่วน k = 8 สั้นกว่าและยังให้ ρ ใกล้เคียง แต่ macro-F1 ลดลงเล็กน้อย

ผลเพิ่มเติมสำหรับบทความ (w = 11, 3 seed)

4. **นัยสำคัญทางสถิติ** (D12, [results/significance/summary.md](results/significance/summary.md)) ที่ k เท่ากัน FlyVec ไม่ต่างจาก word2vec ไบนารีอย่างมีนัยสำคัญในความคล้ายของคำ แย่กว่า fastText ทั้งสองชุดและแย่กว่า word2vec บน SimLex อย่างมีนัยสำคัญ ในงานจัดหมวดข่าว prachathai-67k ดีกว่า GloVe อย่างมีนัยสำคัญทุกค่า k และต่างจาก word2vec กับ fastText ไม่เกิน 0.004 macro-F1 ส่วน wisesight ไม่มีคู่ใดต่างอย่างมีนัยสำคัญ
5. **เวลา** (D13, [results/timing/summary.md](results/timing/summary.md)) เมื่อเทรนด้วย thread เดียวเท่ากันทุกโมเดล FlyVec ใช้ 4.5 นาที ช้ากว่า word2vec (3.6 นาที) 1.25 เท่า เร็วกว่า fastText (6.2 นาที) และ GloVe (19.2 นาที) ตอนใช้งาน รหัส 400 บิตเทียบคู่คำเร็วกว่าเวกเตอร์ทศนิยม 5.8 เท่า และค้นหา 10 คำใกล้ที่สุดเร็วกว่า 2.3 เท่า

ตารางครบทุกค่าอยู่ใน [results/summary.md](results/summary.md) และ [notebooks/results.ipynb](notebooks/results.ipynb)

## การติดตั้ง

ต้องใช้ Python 3.11 ขึ้นไป และเครื่องต้องเข้าถึง `huggingface.co`, CDN ของ Hugging Face (`*.hf.co`) และ `raw.githubusercontent.com` ได้เพื่อดาวน์โหลดข้อมูล

```bash
git clone https://github.com/duckxy166/thai-flyvec.git
cd thai-flyvec
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # เท่ากับ pip install -e ".[dev]" (dependencies อยู่ใน pyproject.toml)
pytest -q
```

ถ้าต้องการเวอร์ชันของ library ที่ตรึงไว้เพื่อให้ติดตั้งซ้ำได้ ให้ใช้ `pip install -r requirements-lock.txt` แล้ว `pip install -e . --no-deps` ไฟล์นี้สร้างด้วย `uv pip compile pyproject.toml --extra dev --universal --python-version 3.11` และทดสอบแล้วว่า `pytest` ผ่านบน Python 3.11 (Windows) ส่วนผลใน `results/` ได้จาก Python 3.13 บนเครื่องที่ระบุใน `results/machine.json` ซึ่งไม่ได้บันทึกเวอร์ชันของ library ทั้งหมดไว้ จึงสร้าง environment เดิมคืนทุกเวอร์ชันไม่ได้ แต่ตัวเลขจะใกล้เคียงกันภายในส่วนเบี่ยงเบนระหว่าง seed

## การใช้งาน

รันทั้ง pipeline ตามลำดับต่อไปนี้ ทุกสคริปต์มีตัวเลือก `--help`

```bash
python scripts/download_data.py          # ดาวน์โหลด Wikipedia, ชุดทดสอบ และ wisesight ไปที่ data/
python scripts/preprocess_corpus.py      # ล้างข้อความ ตัดคำ ~10 ล้านโทเคน → data/processed/
python scripts/train_flyvec.py           # (ไม่บังคับ) เทรน FlyVec 1 รอบ แล้วแสดงคำใกล้เคียงของคำทดสอบ
python scripts/run_experiments.py        # w = 5, 11, 15 × seed 0, 1, 2 → models/, results/*.csv
python scripts/summarize_results.py      # ตาราง results/summary.md และกราฟ results/figures/
streamlit run app/streamlit_app.py       # demo: พิมพ์คำ แล้วดูคำใกล้เคียงของ FlyVec เทียบ word2vec
```

เวลาโดยประมาณบน CPU 4 คอร์: ตัดคำราว 1 นาที, FlyVec 3–10 นาทีต่อการตั้งค่า (3 epoch) โดยเพิ่มขึ้นตาม w, word2vec 2 นาที และ fastText 2–4 นาที (ค่าเฉลี่ยจาก `results/resources.csv` ซึ่งรันครั้งละ 4 การตั้งค่าพร้อมกัน) การทดลองครบทุกการตั้งค่าใช้เวลาราว 40 นาทีเมื่อรันครั้งละ 4 การตั้งค่า

การวิเคราะห์เพิ่มเติมและบทความ (ต้องมีโมเดล w = 11 ครบ 3 seed ใน `models/lr0.3/` รวม GloVe จาก `scripts/run_glove.py`)

```bash
python scripts/run_analysis.py               # คำหายาก, คำนอกคลังศัพท์, จัดหมวดข่าว → results/analysis/ (D11)
python scripts/run_significance.py           # ทดสอบนัยสำคัญของความต่างจาก baseline → results/significance/ (D12)
python scripts/run_timing.py --train         # เวลาเทรน thread เดียว และเวลาตอนใช้งาน → results/timing/ (D13)
python scripts/make_paper_figures.py         # รูปขาวดำของบทความ → docs/paper/figures/
python scripts/make_paper_tables.py --check  # ตารางของบทความจาก results/ และตรวจว่าตรงกับ paper.md
python scripts/build_paper.py --pdf          # docs/paper/thai-flyvec-paper.docx และ PDF (ต้องมี LibreOffice)
```

- รันเฉพาะบางค่า: `python scripts/run_experiments.py --w 11 --seeds 0`
- ใช้โมเดลที่เทรนไว้แล้ว: เพิ่ม `--reuse`
- เปลี่ยน learning rate ของ FlyVec: `--lr` (ค่าเริ่มต้น 0.3 ตาม D10)
- demo: `app/streamlit_app.py` รันในเครื่องได้กับโมเดลที่เทรนเอง

| ขั้น | งาน | ไฟล์ |
|---|---|---|
| 1 | เก็บและทำความสะอาด Thai Wikipedia (regex, normalize) | `scripts/download_data.py`, `src/thai_flyvec/preprocess.py` |
| 2 | ตัดคำ (PyThaiNLP newmm), ตัดประโยค, คลังศัพท์ 20,000 คำ | `scripts/preprocess_corpus.py`, `src/thai_flyvec/preprocess.py` |
| 3 | สร้าง input แบบบริบท + คำเป้าหมาย (หน้าต่าง w คำ) | `src/thai_flyvec/inputs.py` |
| 4 | เทรน FlyVec ด้วย NumPy (K = 400, k = 4, 8, 16, 32, 64) | `scripts/train_flyvec.py`, `src/thai_flyvec/flyvec.py` |
| 5 | Baseline: word2vec, fastText (gensim, 300 มิติ), GloVe และ word2vec แบบไบนารี | `scripts/train_baselines.py`, `src/thai_flyvec/baselines.py`, `scripts/run_glove.py`, `src/thai_flyvec/glove.py` |
| 6 | ประเมินผล | `scripts/run_experiments.py`, `src/thai_flyvec/evaluate.py` |
| 7 | ตารางและกราฟผลลัพธ์ | `scripts/summarize_results.py`, `src/thai_flyvec/report.py`, `notebooks/results.ipynb` |
| 8 | Demo Streamlit | `app/streamlit_app.py` |
| 9 | ทดสอบนัยสำคัญ (multi-bootstrap, Holm) | `scripts/run_significance.py`, `src/thai_flyvec/stats.py` |
| 10 | เวลาเทรนและเวลาตอนใช้งาน | `scripts/run_timing.py`, `src/thai_flyvec/timing.py` |
| 11 | บทความงานประชุมวิชาการ | `docs/paper/paper.md`, `scripts/make_paper_figures.py`, `scripts/make_paper_tables.py`, `scripts/build_paper.py` |

## การประเมินผล

| ด้านที่ประเมิน | ชุดข้อมูล | ตัวชี้วัด |
|---|---|---|
| ความคล้ายคลึงของคำ | TH-WordSim-353, TH-SimLex-999 | Spearman ρ และสัดส่วนคู่คำที่อยู่นอกคลังศัพท์ |
| การจำแนกความรู้สึก | wisesight_sentiment (4 คลาส) | accuracy และ macro-F1 (logistic regression บนค่าเฉลี่ยเวกเตอร์คำ) |
| ทรัพยากร | คลังข้อความเดียวกัน | เวลาเทรน (นาที) และขนาดโมเดล (MB) |
| จัดหมวดข่าว | prachathai-67k (12 หมวด, หลายหมวดต่อข่าว) | macro-F1 และ micro-F1 (logistic regression แบบ one-vs-rest) |
| นัยสำคัญทางสถิติ | ชุดทดสอบทั้ง 4 ชุด | ช่วงความเชื่อมั่น 95% ของความต่างจาก baseline และค่า p ที่ปรับด้วย Holm |
| เวลาตอนใช้งาน | คู่คำสุ่ม 1 ล้านคู่, คลังศัพท์ 20,000 คำ, wisesight test | เวลาต่อการเทียบคู่คำ ต่อการค้นหา 10 คำใกล้ที่สุด และต่อการจำแนกข้อความ |

## โครงสร้าง repository

```
thai-flyvec/
├── app/streamlit_app.py      # demo
├── data/                     # ข้อมูลดิบและที่ประมวลแล้ว (ไม่เก็บใน git) ดู data/README.md
├── docs/                     # การตัดสินใจเชิงออกแบบ บันทึกความคืบหน้า และภาพประกอบ
├── models/                   # โมเดลที่เทรนแล้ว (ไม่เก็บใน git)
├── notebooks/results.ipynb   # สรุปผลเพื่อตอบคำถามวิจัย
├── results/                  # ผลดิบ (CSV) ตาราง และกราฟ (ผลเดิมที่ lr 1.0 อยู่ใน results/archive/)
├── scripts/                  # คำสั่งสำหรับรันแต่ละขั้น
├── src/thai_flyvec/          # โค้ดหลัก
└── tests/                    # ชุดทดสอบ (pytest)
```

## ข้อมูลและสัญญาอนุญาตของข้อมูล

repository นี้ไม่ได้เผยแพร่ข้อมูลดิบ สคริปต์ `scripts/download_data.py` ดาวน์โหลดข้อมูลจากแหล่งต้นทางโดยตรง ผู้ใช้ต้องปฏิบัติตามสัญญาอนุญาตของข้อมูลแต่ละชุด

| ชุดข้อมูล | ใช้สำหรับ | แหล่งที่มา | สัญญาอนุญาต |
|---|---|---|---|
| Thai Wikipedia (`20231101.th`) | คลังข้อความสำหรับเทรน | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | CC BY-SA 3.0 และ GFDL |
| wisesight_sentiment | การจำแนกความรู้สึก | [pythainlp/wisesight_sentiment](https://huggingface.co/datasets/pythainlp/wisesight_sentiment) | CC0 1.0 |
| TH-WordSim-353, TH-SimLex-999 | ความคล้ายคลึงของคำ | [gwohlgen/thai_word_similarity](https://github.com/gwohlgen/thai_word_similarity) | ต้นทางไม่ได้ระบุสัญญาอนุญาต โปรดอ้างอิง Netisopakul et al. (2019) |

รายละเอียดไฟล์ข้อมูลแต่ละไฟล์อยู่ใน [data/README.md](data/README.md)

## การมีส่วนร่วม

ยินดีรับ issue และ pull request ทั้งการรายงานข้อผิดพลาด การเสนอการทดลองเพิ่มเติม และการปรับปรุงเอกสาร โปรดอ่าน [CONTRIBUTING.md](CONTRIBUTING.md) ก่อนส่ง pull request และตรวจสอบว่า `pytest` ผ่านทั้งหมด

## การอ้างอิง

หากนำโค้ดหรือผลการทดลองไปใช้ โปรดอ้างอิงตามไฟล์ [CITATION.cff](CITATION.cff) (GitHub แสดงปุ่ม "Cite this repository" ให้อัตโนมัติ) และอ้างอิงงานต้นฉบับของ FlyVec ด้วย

```bibtex
@software{thai_flyvec_2026,
  author = {สหรัฐ อุดมวัฒน์ทวี},
  title  = {Thai FlyVec: Sparse Binary Word Embeddings for Thai Inspired by the Fruit Fly Brain},
  year   = {2026},
  url    = {https://github.com/duckxy166/thai-flyvec}
}
```

## สัญญาอนุญาต

โค้ดใน repository นี้เผยแพร่ภายใต้สัญญาอนุญาต [MIT](LICENSE) ส่วนข้อมูลที่ดาวน์โหลดจากแหล่งต้นทางอยู่ภายใต้สัญญาอนุญาตของแต่ละแหล่ง ตามตารางในหัวข้อ[ข้อมูลและสัญญาอนุญาตของข้อมูล](#ข้อมูลและสัญญาอนุญาตของข้อมูล)

## ผู้จัดทำ

สหรัฐ อุดมวัฒน์ทวี รายวิชา คพ.374 การประมวลภาษาธรรมชาติ ภาคการศึกษาที่ 1/2569

## เอกสารอ้างอิง

1. Liang, Y., Ryali, C. K., Hoover, B., Grinberg, L., Navlakha, S., Zaki, M. J., & Krotov, D. (2021). [Can a Fruit Fly Learn Word Embeddings?](https://arxiv.org/abs/2101.06887) ICLR 2021. โค้ดและโมเดล: [FlyVec](https://pypi.org/project/flyvec)
2. Netisopakul, P., Wohlgenannt, G., & Pulich, A. (2019). [Word Similarity Datasets for Thai: Construction and Evaluation](https://doaj.org/article/7f756123053e4f89b20baa7af6e5da71). IEEE Access, 7.
3. Netisopakul, P., Wohlgenannt, G., Pulich, A., & Hlaing, Z. Z. (2021). [Improving the state-of-the-art in Thai semantic similarity using distributional semantics and ontological information](https://doaj.org/article/a05d1995d8644219bf3b43bde4dd7461). PLoS ONE, 16(2).
4. Suriyawongkul, A., Chuangsuwanich, E., Chormai, P., & Polpanumas, C. (2019). [PyThaiNLP/wisesight-sentiment](https://huggingface.co/datasets/pythainlp/wisesight_sentiment).
5. Dasgupta, S., Stevens, C. F., & Navlakha, S. (2017). A neural algorithm for a fundamental computing problem. Science, 358(6364), 793–796.
6. Krotov, D., & Hopfield, J. J. (2019). Unsupervised learning by competing hidden units. PNAS, 116(16), 7723–7731.
