import { readFile, writeFile } from 'node:fs/promises';
const read = name => readFile(new URL(name, import.meta.url), 'utf8');
const [template, base, holiday, learn, learningStyle] = await Promise.all(['page.html', 'style.css', 'christmas.css', 'learn.html', 'learning.css'].map(read));
const advanced = template.replace('/* INLINE_STYLE */', () => base + '\n' + holiday);
const beginner = learn.replace('/* LEARNING_STYLE */', () => learningStyle);
await Promise.all([
  writeFile(new URL('transformer.html', import.meta.url), advanced),
  writeFile(new URL('index.html', import.meta.url), beginner),
]);
