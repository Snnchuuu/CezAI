from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from src.reports.formatting import vehicle_name


class ExcelExporter:
    def export_violations(self, violations: list, output_path: str) -> str:
        wb = Workbook()
        ws = wb.active
        ws.title = "Hız İhlalleri"

        headers = [
            "İhlal ID",
            "Plaka",
            "Araç Tipi",
            "Tespit Hızı (km/sa)",
            "Hız Sınırı (km/sa)",
            "Ceza Tutarı (TL)",
            "Ceza Puanı",
            "Tarih",
        ]
        ws.append(headers)

        for cell in ws[1]:
            cell.font = Font(bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='17365D')
            cell.alignment = Alignment(vertical='center')
        ws.row_dimensions[1].height = 30
        ws.freeze_panes = 'A2'
        for column, width in zip('ABCDEFGH', (12, 22, 19, 24, 24, 24, 16, 24)):
            ws.column_dimensions[column].width = width

        for v in violations:
            plate = v.vehicle.plate_number if (v.vehicle and v.vehicle.plate_number) else "Okunamadı"
            v_type = vehicle_name(v.vehicle.vehicle_type if v.vehicle else None)

            ws.append([
                v.id,
                plate,
                v_type,
                v.speed,
                v.speed_limit,
                v.fine_amount,
                v.penalty_points,
                v.timestamp,
            ])

        # FIX-RELEASE-04: retain numeric/date values; formatting belongs to the workbook.
        ws.auto_filter.ref = ws.dimensions
        for row in ws.iter_rows(min_row=2):
            for cell in row[3:5]:
                cell.number_format = '#,##0.00'
            row[5].number_format = '#,##0.00 "TL"'
            row[6].number_format = '0'
            row[7].number_format = 'dd.mm.yyyy hh:mm:ss'

        # Integration: keep OCR/user text literal, including Excel formula prefixes.
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, str):
                    cell.data_type = "s"
        note = wb.create_sheet("Bilgilendirme")
        note.append(["Eğitim amaçlı radar simülasyonu çıktısıdır. Resmî trafik cezası belgesi değildir."])
        try:
            wb.save(output_path)
        finally:
            wb.close()
        return output_path
