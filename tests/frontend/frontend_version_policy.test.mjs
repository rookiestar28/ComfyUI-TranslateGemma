import assert from "node:assert/strict";
import test from "node:test";
import { frontendVersionPolicy } from "./frontend_version_policy.mjs";

test("frontend strategies change at the supported host contract boundaries", () => {
	const cases = [
		["1.55.1", "legacy-leaf", "visible", "widget-key-container"],
		["1.55.2", "legacy-leaf", "connection-suppressed", "widget-key-container"],
		["1.55.18", "legacy-leaf", "connection-suppressed", "widget-key-container"],
		["1.57.0", "legacy-leaf", "connection-suppressed", "widget-key-container"],
		["1.57.1", "treeitem", "connection-suppressed", "widget-key-container"],
		["1.59.15", "treeitem", "connection-suppressed", "widget-key-container"],
		["1.60.3", "treeitem", "connection-suppressed", "widget-key-container"],
		["1.61.0", "treeitem", "connection-suppressed", "widget-key-container"],
		["1.61.1", "treeitem", "connection-suppressed", "resolved-label"],
		["1.61.11", "treeitem", "connection-suppressed", "resolved-label"],
		["1.62.3", "treeitem", "connection-suppressed", "resolved-label"],
		["1.62.4", "treeitem", "connection-suppressed", "resolved-label"],
	];
	for (const [version, nodeLibrary, linkedWidget, vueNumericInput] of cases) {
		assert.deepEqual(frontendVersionPolicy(version, { live: false }), {
			nodeLibrary, linkedWidget, vueNumericInput,
		}, version);
	}
});

test("live selection rejects malformed, prerelease, and out-of-band versions", () => {
	for (const version of [undefined, "unknown", "1.60", "1.61.1-rc.1"]) {
		assert.throws(() => frontendVersionPolicy(version), /stable semantic/);
	}
	for (const version of ["1.55.17", "1.63.0", "2.0.0"]) {
		assert.throws(() => frontendVersionPolicy(version), /Unsupported.*1\.55\.18 through 1\.62\.x/);
	}
	for (const version of ["1.55.18", "1.59.15", "1.61.11", "1.62.4"]) {
		assert.doesNotThrow(() => frontendVersionPolicy(version));
	}
});
