from openpyxl import Workbook
from openpyxl.styles import Font


class ExcelExporter:
    def export_violations(self, violations: list, output_path: str) -> str:
        wb = Workbook()
        ws = wb.active
        ws.title = "Hız İhlalleri"

        headers = [
            "İhlal ID",
            "Plaka",
            "Araç Tipi",
            "Tespit Hızı (km/s)",
            "Hız Sınırı (km/s)",
            "Ceza Tutarı (TL)",
            "Ceza Puanı",
            "Tarih",
        ]
        ws.append(headers)

        for cell in ws[1]:
            cell.font = Font(bold=True)

        for v in violations:
            plate = v.vehicle.plate_number if (v.vehicle and v.vehicle.plate_number) else "Okunamadı"
            v_type = v.vehicle.vehicle_type if v.vehicle else "Bilinmiyor"
            date_str = v.timestamp.strftime("%d.%m.%Y %H:%M") if v.timestamp else "-"

            ws.append([
                v.id,
                plate,
                v_type,
                v.speed,
                v.speed_limit,
                v.fine_amount,
                v.penalty_points,
                date_str,
            ])

        wb.save(output_path)
        return output_path