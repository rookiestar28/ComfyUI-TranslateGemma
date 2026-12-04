import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

test("Vue numeric editing follows the scrub-surface pointer path", () => {
	const spec = readFileSync(new URL("../e2e/tg064_advanced_inputs.spec.mjs", import.meta.url), "utf8");
	const edit = spec.match(/const tokenInput = vueTokenInput\([^\n]+\);([\s\S]*?)\}\s*else\s*\{/);
	assert.ok(edit, "The Vue numeric editing branch must exist");
	const [, steps] = edit;
	assert.doesNotMatch(steps, /\b(?:force\s*:|dispatchEvent\s*\(|evaluate\s*\(|tokenInput\.click\s*\()/);
	assert.match(
		steps,
		/await page\.mouse\.click\([^;]+\);\s*await expect\(tokenInput\)\.toBeFocused\(\);\s*await tokenInput\.fill\("640"\);\s*await tokenInput\.blur\(\);/,
		"A real pointer action must focus the input before it is edited and blurred",
	);
});
