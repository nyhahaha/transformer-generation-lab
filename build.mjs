import { readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
const read = name => readFile(new URL(name, import.meta.url), 'utf8');
const [template, base, holiday, learn, learningStyle, controller, engine, lessons] = await Promise.all(['page.html', 'style.css', 'christmas.css', 'learn.html', 'learning.css', 'learning.js', 'learning-engine.js', 'learning-lessons.js'].map(read));
const hash = value => createHash('sha256').update(value).digest('hex').slice(0,12);
const runtime = controller.replace('./learning-engine.js', './learning-engine.js?v='+hash(engine)).replace('./learning-lessons.js', './learning-lessons.js?v='+hash(lessons));
const skin = base + '\n' + holiday;
const original = template.replace('/* INLINE_STYLE */', () => skin);
const course = learn.replace('/* COURSE_STYLE */', () => skin + '\n' + learningStyle).replace('./learning.js', './learning.runtime.js?v='+hash(runtime));
await Promise.all([
  writeFile(new URL('index.html', import.meta.url), course),
  writeFile(new URL('transformer.html', import.meta.url), original),
  writeFile(new URL('course.html', import.meta.url), course),
  writeFile(new URL('learning.runtime.js', import.meta.url), runtime),
]);
