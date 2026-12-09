def calculate_position_size(
    balance,
    risk_percent,
    entry_price,
    stop_loss
):
    risk_amount = balance * (risk_percent / 100)

    stop_distance = abs(entry_price - stop_loss)

    if stop_distance == 0:
        return 0

    position_size = risk_amount / stop_distance

    return round(position_size, 4)