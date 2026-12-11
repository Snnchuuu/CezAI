"""Display-only Turkish formatting; persisted measurement precision is untouched."""
VEHICLE_NAMES = {'car': 'Otomobil', 'truck': 'Kamyon', 'bus': 'Otobüs', 'motorcycle': 'Motosiklet'}

def vehicle_name(value):
    return VEHICLE_NAMES.get(value, value or 'Bilinmiyor')

def decimal_tr(value):
    return f'{float(value or 0):,.2f}'.replace(',', '_').replace('.', ',').replace('_', '.')
