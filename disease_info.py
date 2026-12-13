"""Agronomic pathology reference catalog for 10 tomato leaf diagnostic classes."""

from __future__ import annotations

from typing import Any, Dict

DISEASE_CATALOG: Dict[str, Dict[str, Any]] = {
    "bacterial_spot": {
        "id": "bacterial_spot",
        "name_id": "Bercak Bakteri",
        "name_en": "Bacterial Spot",
        "scientific_name": "Xanthomonas campestris pv. vesicatoria",
        "category": "Bakteri",
        "severity": "tinggi",
        "severity_label": "Risiko Tinggi",
        "summary": (
            "Infeksi bakteri yang menimbulkan bercak-bercak kecil gelap berminyak pada permukaan daun, "
            "batang, dan buah tomat, terutama saat kelembapan tinggi."
        ),
        "symptoms": [
            "Bercak kecil berwarna cokelat gelap hingga hitam dengan tepi sedikit menguning.",
            "Permukaan bercak tampak basah/berminyak pada fase awal infeksi.",
            "Bercak dapat menyatu menyebabkan jaringan daun mengering dan berlubang.",
        ],
        "recommendations": [
            "Pangkas dan musnahkan daun yang terinfeksi berat untuk menekan penyebaran bakteri.",
            "Hindari penyiraman dari atas tajuk (overhead irrigation) agar percikan air tidak menyebarkan bakteri.",
            "Gunakan bakterisida berbahan aktif tembaga (copper hydroxide) sesuai dosis anjuran.",
            "Lakukan rotasi tanaman dengan famili non-Solanaceae pada musim tanam berikutnya.",
        ],
    },
    "early_blight": {
        "id": "early_blight",
        "name_id": "Hawar Daun Dini",
        "name_en": "Early Blight",
        "scientific_name": "Alternaria solani",
        "category": "Jamur",
        "severity": "tinggi",
        "severity_label": "Risiko Tinggi",
        "summary": (
            "Penyakit jamur yang umumnya mulai menyerang daun bagian bawah terlebih dahulu, ditandai pola "
            "cincin konsentris menyerupai papan target berwarna cokelat tua."
        ),
        "symptoms": [
            "Bercak cokelat tua melingkar dengan cincin konsentris khas (bullseye).",
            "Jaringan daun di sekitar bercak menguning (klorosis) secara bertahap.",
            "Daun tua gugur lebih cepat sehingga mengurangi produktivitas buah.",
        ],
        "recommendations": [
            "Buang daun bagian bawah yang menunjukkan gejala awal dan bersihkan gulma di sekitar bedengan.",
            "Aplikasikan fungisida preventif/kuratif (klorotalonil, mankozeb, atau azoksistrobin).",
            "Berikan mulsa di permukaan tanah untuk mencegah spora tanah terpercik ke daun bawah.",
            "Jaga jarak tanam agar sirkulasi udara antar tanaman tetap lancar.",
        ],
    },
    "healthy": {
        "id": "healthy",
        "name_id": "Daun Tomat Sehat",
        "name_en": "Healthy Leaf",
        "scientific_name": "Solanum lycopersicum (Normal)",
        "category": "Sehat",
        "severity": "normal",
        "severity_label": "Kondisi Sehat",
        "summary": (
            "Daun tomat berada dalam kondisi sehat tanpa gejala infeksi jamur, bakteri, virus, maupun "
            "kerusakan signifikan akibat hama."
        ),
        "symptoms": [
            "Warna hijau segar merata di seluruh helai daun tanpa klorosis atau mosaik.",
            "Tidak ditemukan bercak nekrotik, lapisan spora, maupun keriting abnormal.",
            "Struktur tulang daun dan permukaan helai tampak utuh dan kuat.",
        ],
        "recommendations": [
            "Pertahankan jadwal penyiraman teratur di area perakaran (hindari daun basah di malam hari).",
            "Lanjutkan pemupukan berimbang (NPK dan unsur mikro kalsium/magnesium).",
            "Lakukan pemantauan rutin minimal 2 kali seminggu untuk deteksi dini hama atau penyakit.",
        ],
    },
    "late_blight": {
        "id": "late_blight",
        "name_id": "Hawar Daun Lanjut (Busuk Daun)",
        "name_en": "Late Blight",
        "scientific_name": "Phytophthora infestans",
        "category": "Jamur",
        "severity": "kritis",
        "severity_label": "Risiko Kritis",
        "summary": (
            "Penyakit oomycete yang sangat destruktif dan menyebar cepat pada kondisi sejuk dan lembap, "
            "dapat merusak pertanaman tomat dalam hitungan hari jika tidak segera ditangani."
        ),
        "symptoms": [
            "Bercak lebar tidak beraturan berwarna hijau keabu-abuan hingga cokelat kehitaman yang tampak basah.",
            "Tepi bercak sering dikelilingi halo hijau pucat atau lapisan putih tipis di bawah daun saat lembap.",
            "Daun cepat layu, menghitam, dan membusuk merambat hingga tangkai dan batang.",
        ],
        "recommendations": [
            "Segera isolasi dan musnahkan bagian tanaman terinfeksi; jangan dijadikan kompos.",
            "Aplikasikan fungisida spesifik oomycete (dimetomorf, simoksanil, atau metalaksil) secara berkala.",
            "Tingkatkan ventilasi greenhouse dan kurangi kelembapan berlebih di sekitar tajuk.",
            "Periksa tanaman tetangga setiap hari selama periode cuaca hujan atau berkabut.",
        ],
    },
    "leaf_mold": {
        "id": "leaf_mold",
        "name_id": "Jamur Daun (Kapang Daun)",
        "name_en": "Leaf Mold",
        "scientific_name": "Passalora fulva (Fulvia fulva)",
        "category": "Jamur",
        "severity": "sedang",
        "severity_label": "Risiko Sedang",
        "summary": (
            "Infeksi jamur daun yang sering muncul pada lingkungan berkelembapan tinggi (>85%) seperti "
            "rumah kaca, menghasilkan bercak kuning di permukaan atas dan lapisan beludru di bawah daun."
        ),
        "symptoms": [
            "Bercak kuning pucat hingga kekuningan tidak tegas pada permukaan atas daun.",
            "Lapisan kapang seperti beludru berwarna hijau zaitun hingga ungu keabu-abuan di sisi bawah daun.",
            "Daun melengkung, mengering, dan akhirnya rontok pada serangan lanjut.",
        ],
        "recommendations": [
            "Turunkan kelembapan udara dan perbaiki sirkulasi angin (pruning tunas air dan daun rapat).",
            "Siram tanaman pada pagi hari agar daun cepat kering sebelum malam.",
            "Gunakan fungisida berbahan aktif difenokonazol, klorotalonil, atau tembaga bila infeksi meluas.",
        ],
    },
    "mosaic_virus": {
        "id": "mosaic_virus",
        "name_id": "Virus Mosaik Tomat",
        "name_en": "Tomato Mosaic Virus",
        "scientific_name": "Tomato mosaic virus (ToMV)",
        "category": "Virus",
        "severity": "tinggi",
        "severity_label": "Risiko Tinggi",
        "summary": (
            "Infeksi virus yang sangat menular melalui kontak mekanis (tangan, gunting pangkas, benih), "
            "menyebabkan pola belang hijau tua-terang dan distorsi bentuk daun."
        ),
        "symptoms": [
            "Pola belang (mosaik) hijau tua dan hijau kekuningan tidak merata pada helai daun.",
            "Daun muda dapat tumbuh menyempit, mengerut, atau melengkung abnormal.",
            "Pertumbuhan tanaman terhambat (kerdil) disertai penurunan kualitas buah.",
        ],
        "recommendations": [
            "Cabut dan musnahkan tanaman terinfeksi berat karena infeksi virus tidak dapat disembuhkan secara kimiawi.",
            "Sterilkan peralatan pangkas dan cuci tangan dengan sabun/larutan susu skim sebelum menyentuh tanaman sehat.",
            "Gunakan benih bersertifikat bebas virus dan varietas tomat tahan ToMV.",
        ],
    },
    "septoria_spot": {
        "id": "septoria_spot",
        "name_id": "Bercak Daun Septoria",
        "name_en": "Septoria Leaf Spot",
        "scientific_name": "Septoria lycopersici",
        "category": "Jamur",
        "severity": "sedang",
        "severity_label": "Risiko Sedang",
        "summary": (
            "Penyakit jamur yang menghasilkan sangat banyak bercak kecil bulat dengan pusat abu-abu terang "
            "dan tepi cokelat gelap, umumnya menyebar dari daun bagian bawah ke atas."
        ),
        "symptoms": [
            "Banyak bercak kecil bulat (diameter 1–3 mm) dengan tepi gelap dan bagian tengah keabu-abuan.",
            "Titik hitam halus (piknidia jamur) kerap terlihat di pusat bercak dengan pengamatan dekat.",
            "Daun menguning di antara bercak lalu mengering dan gugur.",
        ],
        "recommendations": [
            "Buang daun bawah yang terinfeksi dan pasang ajir agar daun tidak menyentuh tanah.",
            "Aplikasikan fungisida pelindung seperti klorotalonil, mankozeb, atau tembaga secara rutin.",
            "Bersihkan sisa tanaman pasca panen karena jamur dapat bertahan pada seresah daun.",
        ],
    },
    "spotted_spider_mites": {
        "id": "spotted_spider_mites",
        "name_id": "Serangan Tungau Laba-laba",
        "name_en": "Two-Spotted Spider Mites",
        "scientific_name": "Tetranychus urticae",
        "category": "Hama",
        "severity": "sedang",
        "severity_label": "Risiko Sedang",
        "summary": (
            "Serangan hama tungau mikroskopis yang menghisap cairan sel di permukaan bawah daun, "
            "berkembang pesat pada kondisi cuaca panas dan kering."
        ),
        "symptoms": [
            "Bintik-bintik halus kekuningan atau keputihan (stippling) tersebar di permukaan atas daun.",
            "Helai daun berubah kusam/perunggu dan dapat ditemukan jaring halus di sisi bawah daun.",
            "Daun mengering dan rontok bila populasi tungau tinggi.",
        ],
        "recommendations": [
            "Semprot sisi bawah daun dengan air bertekanan sedang atau larutan sabun insektisida/minyak nimba (neem oil).",
            "Gunakan akarisida selektif (abamektin atau spiromesifen) apabila serangan parah.",
            "Jaga kelembapan optimal tanaman dan hindari insektisida spektrum luas yang membunuh predator alami.",
        ],
    },
    "target_spot": {
        "id": "target_spot",
        "name_id": "Bercak Target",
        "name_en": "Target Spot",
        "scientific_name": "Corynespora cassiicola",
        "category": "Jamur",
        "severity": "sedang",
        "severity_label": "Risiko Sedang",
        "summary": (
            "Infeksi jamur daun yang membentuk lesi cokelat berbentuk cincin dengan tepi kuning tipis, "
            "dapat menurunkan luas fotosintesis secara signifikan bila dibiarkan."
        ),
        "symptoms": [
            "Bercak cokelat bulat hingga lonjong yang melebar membentuk zona konsentris.",
            "Bagian tengah bercak sering tampak lebih pucat/cokelat muda dan rapuh.",
            "Serangan berat menyebabkan defoliasi daun dimulai dari kanopi bagian bawah.",
        ],
        "recommendations": [
            "Lakukan pemangkasan daun yang terlalu rimbun untuk mempercepat pengeringan embun pagi.",
            "Gunakan fungisida efektif terhadap Corynespora (azoksistrobin, boskalid, atau klorotalonil).",
            "Terapkan sanitasi lahan dan rotasi tanaman untuk memutus siklus inokulum jamur.",
        ],
    },
    "yellow_leaf_curl": {
        "id": "yellow_leaf_curl",
        "name_id": "Virus Keriting Daun Kuning",
        "name_en": "Tomato Yellow Leaf Curl Virus",
        "scientific_name": "Tomato yellow leaf curl virus (TYLCV)",
        "category": "Virus",
        "severity": "kritis",
        "severity_label": "Risiko Kritis",
        "summary": (
            "Penyakit virus utama pada tanaman tomat yang ditularkan oleh kutu kebul (Bemisia tabaci), "
            "menyebabkan tepi daun menguning, menggulung ke atas, dan tanaman kerdil."
        ),
        "symptoms": [
            "Daun muda menguning mencolok terutama di bagian tepi dan antar tulang daun.",
            "Helai daun menggulung ke atas berbentuk mangkuk/sendok (cupping) dan mengecil.",
            "Pertumbuhan tunas terhenti, bunga mudah rontok, dan pembentukan buah menurun drastis.",
        ],
        "recommendations": [
            "Kendalikan vektor kutu kebul (Bemisia tabaci) menggunakan yellow sticky trap dan jaring serangga.",
            "Aplikasikan insektisida nabati (minyak nimba) atau sistemik selektif sesuai ambang kendali.",
            "Cabut tanaman yang terinfeksi pada fase awal pertumbuhan agar tidak menjadi sumber penularan.",
            "Gunakan mulsa plastik perak dan tanam varietas tomat toleran TYLCV.",
        ],
    },
}


def get_disease_info(class_name: str) -> Dict[str, Any]:
    if class_name in DISEASE_CATALOG:
        return DISEASE_CATALOG[class_name]
    pretty = class_name.replace("_", " ").title()
    return {
        "id": class_name,
        "name_id": pretty,
        "name_en": pretty,
        "scientific_name": "-",
        "category": "Klasifikasi",
        "severity": "sedang",
        "severity_label": "Perlu Pemeriksaan",
        "summary": f"Kelas terdeteksi oleh model EfficientNetB0: {pretty}.",
        "symptoms": ["Periksa kondisi bercak, warna, dan tekstur daun secara langsung."],
        "recommendations": ["Lakukan pengamatan lapangan dan konsultasikan penanganan agronomi."],
    }
