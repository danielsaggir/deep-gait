import { TickRing } from "./TickRing";

type State = "idle" | "analyzing" | "match" | "uncertain" | "different" | "error";

type Thresholds = {
  strongMatch: number;
  likelyMatch: number;
  uncertain: number;
  likelyDifferent: number;
};

type Props = {
  state: State;
  /** Real classifier probability in [0,1]. Null until the model returns. */
  probability: number | null;
  threshold: number;
  thresholds?: Thresholds;
};

const ARC_RADIUS = 70;
const ARC_CIRCUMFERENCE = 2 * Math.PI * ARC_RADIUS;

export function ReactorCore({ state, probability, threshold, thresholds }: Props) {
  const shown = probability ?? 0;
  const dashOffset = ARC_CIRCUMFERENCE * (1 - shown);
  const marks = thresholds
    ? [thresholds.likelyDifferent, thresholds.uncertain, thresholds.likelyMatch, thresholds.strongMatch]
    : [threshold];

  return (
    <div className={`reactor reactor-${state}`}>
      <svg viewBox="0 0 200 200" className="reactor-svg" aria-hidden="true">
        <defs>
          <linearGradient id="reactorArcGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="var(--accent)" />
            <stop offset="50%" stopColor="var(--indigo)" />
            <stop offset="100%" stopColor="var(--accent-bright)" />
          </linearGradient>
          <radialGradient id="coreGlow">
            <stop offset="0%" stopColor="currentColor" stopOpacity="0.55" />
            <stop offset="55%" stopColor="var(--indigo)" stopOpacity="0.15" />
            <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
          </radialGradient>
        </defs>

        <circle cx="100" cy="100" r="62" fill="url(#coreGlow)" className="reactor-glow" />

        <TickRing radius={94} count={60} length={4} opacity={0.25} spin={110} majorEvery={5} />
        <circle cx="100" cy="100" r="86" className="ring hairline" />
        <TickRing radius={82} count={30} length={5} opacity={0.38} spin={-58} majorEvery={6} />

        <circle cx="100" cy="100" r={ARC_RADIUS} className="ring track" />
        <circle
          cx="100"
          cy="100"
          r={ARC_RADIUS}
          className="ring value-arc"
          strokeDasharray={ARC_CIRCUMFERENCE}
          strokeDashoffset={dashOffset}
          transform="rotate(-90 100 100)"
        />
        {marks.map((value) => (
          <line
            key={value}
            x1="100"
            y1={100 - ARC_RADIUS - (value === threshold ? 8 : 5)}
            x2="100"
            y2={100 - ARC_RADIUS + (value === threshold ? 8 : 5)}
            className="threshold-mark"
            opacity={value === threshold ? 1 : 0.45}
            transform={`rotate(${value * 360} 100 100)`}
          />
        ))}

        <circle cx="100" cy="100" r="58" className="ring hairline" />
        <g className="spokes">
          {[0, 45, 90, 135, 180, 225, 270, 315].map((a) => (
            <line key={a} x1="100" y1="42" x2="100" y2="50" transform={`rotate(${a} 100 100)`} />
          ))}
        </g>

        <circle cx="100" cy="100" r="46" className="ring arc-segment segment-a" />
        <circle cx="100" cy="100" r="38" className="ring arc-segment segment-b" />
        <circle cx="100" cy="100" r="28" className="ring hairline" />
        <circle cx="100" cy="100" r="2.5" className="core-pin" />
      </svg>

      {state === "analyzing" ? <div className="reactor-sweep" aria-hidden="true" /> : null}

      <div className="reactor-readout">
        {probability === null ? (
          <>
            <span className="readout-idle">
              {state === "analyzing"
                ? "Working"
                : state === "error"
                  ? "Stopped"
                  : "Standby"}
            </span>
            <span className="readout-sub">DeepGait</span>
          </>
        ) : (
          <>
            <span className="readout-label">Match probability</span>
            <span className="readout-value">{(shown * 100).toFixed(1)}%</span>
            <span className="readout-sub">Likely match ≥ {(threshold * 100).toFixed(0)}%</span>
          </>
        )}
      </div>
    </div>
  );
}
