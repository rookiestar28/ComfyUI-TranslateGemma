// Raise this only after a live Classic and Vue run on the new minor.
const NEWEST_VERIFIED_MINOR = 62;

function stableVersionParts(version) {
	const match = typeof version === "string" && /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$/.exec(version);
	if (!match) throw new Error("Expected a stable semantic ComfyUI frontend version.");
	const parts = match.slice(1).map(Number);
	if (!parts.every(Number.isSafeInteger)) throw new Error("Invalid ComfyUI frontend version.");
	return parts;
}

export function frontendVersionPolicy(version, { live = true } = {}) {
	const [major, minor, patch] = stableVersionParts(version);
	if (major !== 1 || minor > NEWEST_VERIFIED_MINOR || (live && (minor < 55 || (minor === 55 && patch < 18)))) {
		throw new Error(
			`Unsupported ComfyUI frontend version for the E2E harness. Supported live range: 1.55.18 through 1.${NEWEST_VERIFIED_MINOR}.x.`,
		);
	}
	const atLeast = (boundaryMinor, boundaryPatch) =>
		minor > boundaryMinor || (minor === boundaryMinor && patch >= boundaryPatch);
	return {
		nodeLibrary: atLeast(57, 1) ? "treeitem" : "legacy-leaf",
		linkedWidget: atLeast(55, 2) ? "connection-suppressed" : "visible",
		vueNumericInput: atLeast(61, 1) ? "resolved-label" : "widget-key-container",
	};
}
