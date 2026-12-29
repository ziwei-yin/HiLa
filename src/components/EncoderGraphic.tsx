import { memo } from 'react';
import { ids } from '../lib/metrics';
import meg from '../data/meg.json?preview';
import press from '../data/press.json';

// All coordinates refer to the same 600-unit strip. Only the input traces
// encode measured values. Matrix sheets and connections are schematic.
export const moduleWidths = [91, 87, 76, 101, 90, 85];
export const branchInks = [
  'var(--chart-secondary, var(--copper))',
  'var(--chart-third, var(--violet))',
  'var(--chart-fourth, var(--teal))',
];

function GridPlane({
  x,
  y,
  w,
  h,
  axes = false,
}: {
  x: number;
  y: number;
  w: number;
  h: number;
  axes?: boolean;
}) {
  const cols = 6,
    rows = 10;
  return (
    <g transform={`translate(${x},${y}) skewY(-24)`}>
      <rect width={w} height={h} fill="var(--surface,white)" />
      <rect width={w} height={h} fill="currentColor" fillOpacity=".055" stroke="currentColor" />
      <g stroke="currentColor" opacity=".4" strokeWidth=".65">
        {ids(cols - 1).map((i) => (
          <path key={i} d={`M${(w * (i + 1)) / cols} 0v${h}`} />
        ))}
        {ids(rows - 1).map((i) => (
          <path key={i} d={`M0 ${(h * (i + 1)) / rows}h${w}`} />
        ))}
      </g>
      {axes && (
        <g fill="currentColor" fillOpacity=".45">
          <rect x={w / 3} width={w / cols} height={h} />
          <rect y={h * 0.4} width={w} height={h / rows} />
        </g>
      )}
    </g>
  );
}

const Traces = memo(function Traces({ seq, pos }: { seq: number; pos: number }) {
  const start = press[seq].anchor[pos] * 4;
  return meg[seq].traces.map((trace, i) => {
    const y = 16 + 11.25 * i;
    const samples = trace.slice(start, start + 50);
    const points = samples.map((v, t) => t * 1.6 + ',' + (y - v * 16).toFixed(2));
    return (
      <g key={i} fill="none" stroke="currentColor">
        <polyline points={points.join(' ')} />
        <path opacity=".45" d={`M${points.at(-1)} C96 ${y}, 93 ${45 + i * 7}, 113 ${45 + i * 7}`} />
      </g>
    );
  });
});

function Adapter() {
  return (
    <g>
      <GridPlane x={105} y={49} w={35} h={77} />
      <GridPlane x={116} y={47} w={35} h={77} />
      <GridPlane x={127} y={45} w={35} h={77} />
      <path stroke="currentColor" fill="none" d="M133 129v-13m-3 4 3-4 3 4" />
      <text x={133} y={143} textAnchor="middle" fill="currentColor">
        ID
      </text>
    </g>
  );
}

function Mixer() {
  return (
    <g stroke="currentColor">
      {ids(9).map((i) => (
        <g key={i}>
          <path d={`M162 ${39 + 8 * i} L193 ${34 + i * 11}`} opacity=".38" />
          {ids(5).map((j) => (
            <path
              key={j}
              d={`M193 ${34 + i * 11} L238 ${42 + j * 18}`}
              opacity={j === 2 ? 0.65 : 0.22}
              strokeWidth=".8"
            />
          ))}
          <circle cx="193" cy={34 + i * 11} r="2.35" fill="var(--surface,white)" />
        </g>
      ))}
      {ids(5).map((i) => (
        <g key={i}>
          <path d={`M238 ${42 + 18 * i} L274 ${30 + 24 * i}`} opacity=".55" />
          <circle cx="238" cy={42 + 18 * i} r="2.75" fill="currentColor" />
        </g>
      ))}
    </g>
  );
}

function FilterBank() {
  return (
    <g stroke="currentColor">
      {ids(5).map((i) => {
        const y = 30 + i * 24;
        return (
          <g key={i}>
            <path d={`M321 ${y} C341 ${y} 337 ${53 + i * 12} 366 ${53 + i * 12}`} fill="none" opacity=".55" />
            <g transform={`translate(272,${y - 6})`}>
              <rect width="50" height="12" fill="var(--surface,white)" />
              <rect
                x={4 * (4 - i)}
                width={6 + i * 11}
                height="12"
                fill="currentColor"
                fillOpacity=".35"
                stroke="none"
              />
              {ids(9).map((j) => (
                <path key={j} d={`M${5 * (j + 1)} 0v12`} opacity=".5" strokeWidth=".65" />
              ))}
            </g>
          </g>
        );
      })}
    </g>
  );
}

function Attention() {
  return (
    <g>
      {ids(4).map((i) => (
        <GridPlane key={i} x={365 + i * 10} y={47} w={39} h={80} axes={i === 3} />
      ))}
    </g>
  );
}

function Bottleneck() {
  return (
    <>
      <g stroke="currentColor" fill="none">
        {ids(10).map((i) => (
          <path
            key={i}
            opacity=".48"
            d={`M434 ${42 + i * 8} C459 ${42 + i * 8} 451 ${61 + i * 4} 470 ${61 + i * 4}`}
          />
        ))}
      </g>
      {ids(7).map((i) => (
        <g key={i} fill="currentColor" stroke="currentColor">
          <rect
            x="470"
            y={56 + i * 6.5}
            width="26"
            height="5"
            fillOpacity={0.07 + (i % 3) * 0.14}
            strokeWidth=".7"
          />
        </g>
      ))}
      <text x="483" y="46" textAnchor="middle" fill="currentColor">
        μ
      </text>
      <path d="M483 101v12" stroke="currentColor" strokeDasharray="2 2" />
      <text x="483" y="127" textAnchor="middle" fill="currentColor">
        KL
      </text>
    </>
  );
}

export function EncoderGraphic({
  seq,
  pos,
  active,
  select,
}: {
  seq: number;
  pos: number;
  active: number;
  select: (index: number) => void;
}) {
  return (
    <svg className="encoder-graphic" viewBox="0 0 600 156" preserveAspectRatio="none" aria-hidden="true">
      {[
        <Traces seq={seq} pos={pos} />,
        <Adapter />,
        <Mixer />,
        <FilterBank />,
        <Attention />,
        <Bottleneck />,
      ].map((part, i) => (
        <g key={i} data-selected={i === active}>
          {part}
        </g>
      ))}
      {branchInks.map((color, i) => (
        <g
          key={i}
          stroke={color}
          fill="none"
          className="flow-path"
          data-selected={i + moduleWidths.length === active}
        >
          {/* Extend each table button's pointer target to its incoming bundle. */}
          <rect
            className="flow-bundle"
            x="530"
            y={52 * i}
            width="70"
            height="52"
            onClick={() => select(moduleWidths.length + i)}
          />
          {ids(9).map((j) => {
            const y = 26 + i * 52 + (j - 4) * 2;
            return <path key={j} d={`M496 ${59 + i * 15 + j} C541 ${59 + i * 15 + j}, 544 ${y}, 600 ${y}`} />;
          })}
        </g>
      ))}
    </svg>
  );
}
