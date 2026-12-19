"""FIX-RELEASE-02: presentation consumes current pipeline eligibility/policy results."""
def vehicle_status(observation):
    m = observation.measurement
    if observation.inside_measurement_area is False or m.reason == 'outside_measurement_area':
        return '#9CA3AF', 'Alan dışında'
    if not m.penalty_eligible:
        return '#EAB308', ('Ölçüm geçersiz' if not m.is_valid and m.display_speed is not None
                           else 'Güncel ölçüm yok')
    if m.display_speed <= observation.speed_limit:
        return '#22C55E', 'Sınıra uygun'
    if observation.penalizable:
        return '#EF4444', 'Cezaya tabi ihlal'
    return '#F97316', 'Limit aşımı · ceza eşiği altında'
