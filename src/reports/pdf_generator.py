import os

from fpdf import FPDF


class ViolationPdfGenerator:
    def genarete_notice(self, violation, output_path: str):
        pdf = FPDF()
        pdf.add_page()

        font_path = r"C:\Windows\Fonts\arial.ttf"
        bold_font_path = r"C:\Windows\Fonts\arialbd.ttf"

        if os.path.exists(font_path):
            pdf.add_font("ArialTR", "", font_path)
            pdf.add_font(
                "ArialTR",
                "B",
                bold_font_path if os.path.exists(bold_font_path) else font_path,
            )
            font_family = "ArialTR"
        else:
            font_family = "Helvetica"

        pdf.set_font(font_family, "B", 16)
        pdf.cell(
            0,
            12,
            "CezAI - TRAFİK HIZ İHLALİ TESPİT TUTANAĞI",
            new_x="LMARGIN",
            new_y="NEXT",
            align="C",
        )
        pdf.ln(6)

        # 2. İhlal Detayları Tablosu
        plate = (
            violation.vehicle.plate_number
            if (violation.vehicle and violation.vehicle.plate_number)
            else "Okunamadı"
        )
        v_type = violation.vehicle.vehicle_type if violation.vehicle else "Bilinmiyor"
        date_str = (
            violation.timestamp.strftime("%d.%m.%Y %H:%M")
            if violation.timestamp
            else "-"
        )

        rows = [
            ("Tutanak / İhlal No:", str(violation.id)),
            ("İhlal Tarihi ve Saati:", date_str),
            ("Araç Plakası:", plate),
            ("Araç Sınıfı:", v_type),
            ("Tespit Edilen Hız:", f"{violation.speed} km/s"),
            ("Yasal Hız Sınırı:", f"{violation.speed_limit} km/s"),
            ("İdari Para Cezası:", f"{violation.fine_amount} TL"),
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
            pdf.image(violation.evidence_image_path, w=150)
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

