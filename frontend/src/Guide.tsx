import { Scan, SunMedium, Focus, Shrimp } from "lucide-react";

export function Brand() {
  return (
    <div className="brand">
      <span>
        <Shrimp size={27} />
      </span>
      AquaVision <b>AI</b>
    </div>
  );
}

function Tray() {
  return (
    <svg
      viewBox="0 0 352 174"
      role="img"
      aria-label="Top view of a check tray with the entire rim in frame"
      className="tray"
    >
      <defs>
        <pattern
          id="mesh"
          width="4"
          height="4"
          patternUnits="userSpaceOnUse"
          patternTransform="rotate(30)"
        >
          <rect width="4" height="4" fill="#c1e5e7" />
          <path d="M0 4V0H4" stroke="#80b6be" fill="none" />
        </pattern>
        <linearGradient id="body" x1="0" y1="0" x2="0" y2="1">
          <stop stopColor="#537887" />
          <stop offset=".56" stopColor="#cce3dd" />
          <stop offset="1" stopColor="#7bacac" />
        </linearGradient>
        <g
          id="p"
          stroke="#345c6b"
          strokeWidth=".85"
          strokeLinecap="round"
          fill="none"
        >
          <path d="M-12 1Q-23 0 -30 -12M-14 1Q-30 -4 -35 5M-10 2l-4 6m7 -6 -3 8m6 -7 -2 6m6 -6 -1 6m4 -6 1 5" />
          <path
            d="M-21 -4L-15 -3Q8 -10 15 8L21 8L17 11L21 13L14 12L12 16L12 10Q9 4 0 4Q-14 6 -16 0Z"
            fill="url(#body)"
          />
          <path d="M-3 -4Q1 -1 -2 4M2 -4Q6 -1 2 4M7 -2Q10 1 6 5M11 1Q14 5 9 6M14 5L11 8" />
          <circle cx="-14" cy="-1" r="1.2" fill="#132f40" />
        </g>
      </defs>
      <rect width="352" height="174" fill="#e2f4f4" />
      <g fill="none" stroke="#b8e3e3" strokeWidth="1.5">
        {[0, 1, 2, 3].map((i) => (
          <path
            key={i}
            transform={"translate(0 " + i * 9 + ")"}
            d="M-10 96Q35 106 56 84T151 67T248 57T370 25"
          />
        ))}
      </g>
      <g stroke="#3d818b" fill="none" strokeWidth="2">
        <path d="M120 34L89 0M232 34L263 0M120 140L89 174M232 140L263 174" />
      </g>
      <circle cx="176" cy="91" r="74" fill="#99ced2" />
      <circle
        cx="176"
        cy="87"
        r="73"
        stroke="#175573"
        strokeWidth="5"
        fill="#5da6b2"
      />
      <circle
        cx="176"
        cy="87"
        r="66"
        stroke="#2a718a"
        strokeWidth="2"
        fill="url(#mesh)"
      />
      <use href="#p" transform="translate(168 47) rotate(-24) scale(.89)" />
      <use href="#p" transform="translate(212 70) rotate(68)" />
      <use href="#p" transform="translate(138 81) rotate(94) scale(.9)" />
      <use href="#p" transform="translate(175 88) rotate(155) scale(.82)" />
      <use href="#p" transform="translate(197 120) rotate(-32)" />
      <use href="#p" transform="translate(153 122) rotate(201) scale(.69)" />
      <path
        d="M73 39V20H92M260 20H279V39M73 135V154H92M260 154H279V135"
        stroke="#00887e"
        strokeWidth="3"
        strokeLinecap="round"
        fill="none"
      />
    </svg>
  );
}

export function Guide() {
  return (
    <aside className="card guide">
      <h2>Photo guide</h2>
      <Tray />
      <ul>
        {(
          [
            [
              Scan,
              "Frame the whole tray",
              "Hold your phone directly above it.",
            ],
            [SunMedium, "Use even light", "Avoid glare, shadows and flash."],
            [Focus, "Keep prawns in focus", "Hold steady and tap to focus."],
          ] as const
        ).map(([Icon, title, desc]) => (
          <li key={title}>
            <Icon size={21} />
            <div>
              <strong>{title}</strong>
              <p>{desc}</p>
            </div>
          </li>
        ))}
      </ul>
    </aside>
  );
}
