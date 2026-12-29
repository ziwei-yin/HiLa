import groups from '../data/press.json';
import { useTranslation } from '../lib/language';
import { fingers } from '../lib/metrics';

type Props = {
  seq: number;
  finger: number;
  select: (row: number, finger: number, preview?: boolean) => void;
  predict?: (row: number, position: number) => number;
};

export function TapOrders({ seq, finger, select, predict }: Props) {
  const { tr } = useTranslation();
  return groups.map(({ order }, i) => (
    <div
      className="motor-order"
      data-current={seq === i}
      key={i}
      role="group"
      aria-label={tr('Sequence') + ' ' + (i ? 'B' : 'A')}
    >
      <span className="order-name">
        {tr('Order')} {i ? 'B' : 'A'}
        {predict && (
          <small title={tr('Highest-scoring sequence class')}>
            {tr('Model →')} {predict(i, order.indexOf(finger))}
          </small>
        )}
      </span>
      {order.map((n) => (
        <button
          key={n}
          type="button"
          aria-pressed={seq === i && n === finger}
          data-peer={seq !== i && n === finger}
          onPointerEnter={(event) => {
            if (event.pointerType === 'mouse') select(i, n, true);
          }}
          onClick={() => select(i, n)}
        >
          {tr(fingers[n])}
        </button>
      ))}
    </div>
  ));
}
