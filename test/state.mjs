// Reads the core's StateField and Down enums from core/deadweight.cc, so the tests and the scene
// film name state fields and floor activities without a copy that can drift. Works on the source
// text, so the browser film can use it too.
export function parseCore(src) {
  const block = (head) => src.slice(src.indexOf(head), src.indexOf('}', src.indexOf(head)));
  const raw = { kLimbCount: 6 };
  let next = 0;
  for (const m of block('enum StateField : int {').matchAll(/\b(kSf\w+)(?:\s*=\s*([^,\n]+))?/g)) {
    if (m[1] === 'kSfStride') continue;
    const at = m[2] ? m[2].trim() : null;
    if (at !== null) next = at.split('+').reduce((sum, t) => sum + (/^\d+$/.test(t.trim()) ? Number(t) : raw[t.trim()]), 0);
    raw[m[1]] = next++;
  }
  const fields = Object.fromEntries(Object.entries(raw).filter(([k]) => k.startsWith('kSf')).map(([k, v]) => [k[3].toLowerCase() + k.slice(4), v]));
  const down = block('enum class Down : int {').match(/\{([^}]*)/)[1].split(',').map((s) => s.trim()).filter((s) => s && s !== 'kCount');
  return { fields, down };
}

export async function loadCoreEnums() {
  const fs = await import('fs');
  return parseCore(fs.readFileSync(new URL('../core/deadweight.cc', import.meta.url), 'utf8'));
}
