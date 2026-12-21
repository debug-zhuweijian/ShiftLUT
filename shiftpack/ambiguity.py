"""Count admissible int8 source tables with identical centered knots and group sum."""
import csv
from math import log2

from .codec import ROOT, SPECS, load_source


def multiplicity(curves):
    """Coefficient of the desired sum in a product of finite geometric series."""
    target = 0
    widths = []
    for v in curves:
        # For a replacement anchor a, all centered knots v-v[0]+a must fit int8.
        lo = -128 - int(v.min()) + int(v[0])
        hi = 127 - int(v.max()) + int(v[0])
        target += int(v[0]) - lo
        widths.append(hi - lo)
    # Coefficients are symmetric. Truncate above target; later degrees cannot decrease.
    target = min(target, sum(widths) - target)
    coeff = [1]
    for width in widths:
        accum = 0
        new = []
        for j in range(min(target + 1, len(coeff) + width)):
            if j < len(coeff):
                accum += coeff[j]
            if j > width:
                accum -= coeff[j - width - 1]
            new.append(accum)
        coeff = new
    return coeff[target]


def main():
    print('All-pool representation | admissible signed-byte anchors | exact integer counts')
    print('model    groups  ambiguous  free axes    log2(count)   fixed-length bits')
    with (ROOT/'results/ambiguity.csv').open('w', newline='') as stream:
        csvout = csv.writer(stream)
        csvout.writerow(['model', 'layer', 'out', 'inputs', 'multiplicity', 'log2_count'])
        for key in SPECS:
            _, layers = load_source(key)
            total = 1
            groups = ambiguous = axes = 0
            for layer in layers:
                ni, no = layer.steps.shape
                for j in range(no):
                    n = multiplicity(layer.curves[j::no])
                    assert n >= 1
                    groups += 1
                    ambiguous += n > 1
                    axes += ni - 1
                    total *= n
                    csvout.writerow([key, layer.name, j, ni, n, log2(n)])
            print(f'{key:5} {groups:9} {ambiguous:10} {axes:10} {log2(total):14.2f} '
                  f'{(total-1).bit_length():19}')


if __name__ == '__main__':
    main()
