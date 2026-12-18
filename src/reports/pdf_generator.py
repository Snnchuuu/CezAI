import os
from pathlib import Path

from fpdf import FPDF
from PIL import Image
from src.reports.formatting import vehicle_name, decimal_tr


class ViolationPdfGenerator:
    def genarete_notice(self, violation, output_path: str):
        pdf = FPDF()
        pdf.add_page()

        # Integration: embed Unicode fonts portably; Helvetica cannot encode Turkish.
        font_path, bold_font_path = self._font_paths()
        pdf.add_font("ArialTR", "", str(font_path))
        pdf.add_font("ArialTR", "B", str(bold_font_path))
        font_family = "ArialTR"

        pdf.set_font(font_family, "B", 16)
        pdf.cell(
            0,
            12,
            "CezAI - EĞİTİM AMAÇLI İHLAL RAPORU",
            new_x="LMARGIN",
            new_y="NEXT",
            align="C",
        )
        # Integration: this project output must not imply an official traffic notice.
        pdf.set_font(font_family, "", 10)
        pdf.multi_cell(0, 6, "Üniversite projesi. Eğitim amaçlı radar simülasyonu çıktısıdır. Resmî trafik cezası belgesi değildir.",
                       new_x="LMARGIN", new_y="NEXT", align="C")
        pdf.ln(6)

        # 2. İhlal Detayları Tablosu
        plate = (
            violation.vehicle.plate_number
            if (violation.vehicle and violation.vehicle.plate_number)
            else "Okunamadı"
        )
        v_type = vehicle_name(violation.vehicle.vehicle_type if violation.vehicle else None)
        date_str = (
            violation.timestamp.strftime("%d.%m.%Y %H:%M")
            if violation.timestamp
            else "-"
        )

        rows = [
            ("Rapor / İhlal No:", str(violation.id)),
            ("İhlal Tarihi ve Saati:", date_str),
            ("Araç Plakası:", plate),
            ("Araç Sınıfı:", v_type),
            ("Tespit Edilen Hız:", f"{decimal_tr(violation.speed)} km/sa"),
            ("Proje Hız Limiti:", f"{decimal_tr(violation.speed_limit)} km/sa"),
            ("Simülasyon Ceza Tutarı:", f"{decimal_tr(violation.fine_amount)} TL"),
            ("Sürücü Ceza Puanı:", f"{violation.penalty_points} Puan"),
        ]

        for label, value in rows:
            pdf.set_font(font_family, "B", 11)
            pdf.cell(65, 10, label, border=1)
            pdf.set_font(font_family, "", 11)
            pdf.cell(0, 10, f"  {value}", border=1, new_x="LMARGIN", new_y="NEXT")

        pdf.ln(10)

        # 3. Kanıt Görüntüsü
        pdf.set_font(font_family, "B", 12)
        pdf.cell(0, 10, "İhlal Anı Kanıt Görüntüsü:", new_x="LMARGIN", new_y="NEXT")

        if violation.evidence_image_path and os.path.exists(
            violation.evidence_image_path
        ):
            # FIX-RELEASE-04: fit even portrait evidence inside the remaining page.
            with Image.open(violation.evidence_image_path) as image:
                width, height = image.size
            max_width = pdf.w - pdf.l_margin - pdf.r_margin
            max_height = pdf.h - pdf.b_margin - pdf.get_y() - 8
            scale = min(max_width / width, max_height / height)
            pdf.image(violation.evidence_image_path, x=pdf.l_margin+(max_width-width*scale)/2,
                      y=pdf.get_y(), w=width*scale, h=height*scale)
        else:
            pdf.set_font(font_family, "", 10)
            pdf.cell(
                0,
                10,
                "(Sistemde bu ihlale ait kanıt fotoğrafı bulunmamaktadır.)",
                new_x="LMARGIN",
                new_y="NEXT",
            )

        pdf.output(output_path)
        return output_path


    def _font_paths(self):
        override = os.environ.get("CEZAI_REPORT_FONT")
        candidates = [Path(override)] if override else [
            Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/arial.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
            Path("/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf"),
            Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        ]
        for regular in candidates:
            if regular.is_file():
                for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "Arial Bold.ttf"):
                    bold = regular.with_name(name)
                    if bold.is_file():
                        return regular, bold
                return regular, regular
        raise ValueError("Türkçe PDF için Unicode TTF yazı tipi bulunamadı. CEZAI_REPORT_FONT yolunu ayarlayın.")
