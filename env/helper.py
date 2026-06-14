

def linear_interpolate_value(ts: list[float], ys: list[float], t: float):
    if t <= ts[0]:
        return ys[0]
    if t >= ts[-1]:
        return ys[-1]
    
    for t_start, t_end, y_start, y_end in zip(ts[:-1], ts[1:], ys[:-1], ys[1:]):
        if t_start <= t < t_end:
            s = (t - t_start) / (t_end - t_start)
            return y_end * s + y_start * (1.0 - s)

    return ys[0]
