import { readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
const read = name => readFile(new URL(name, import.meta.url), 'utf8');
const [template, base, holiday, learn, learningStyle, controller, engine, lessons, workbench, app, workspace, bank, effects, exploreQuiz, quizStyle, reader, faq] = await Promise.all(['page.html', 'style.css', 'christmas.css', 'learn.html', 'learning.css', 'learning.js', 'learning-engine.js', 'learning-lessons.js', 'workbench.css', 'app.js', 'workspace.js', 'quiz-bank.js', 'quiz-effects.js', 'exploration-quiz.js', 'quiz.css', 'reader-layout.js', 'faq.html'].map(read));
const hash = value => createHash('sha256').update(value).digest('hex').slice(0,12);
const quizImports = source => source.replace('./quiz-bank.js', './quiz-bank.js?v='+hash(bank)).replace('./quiz-effects.js', './quiz-effects.js?v='+hash(effects));
const runtime = quizImports(controller).replace('./learning-engine.js', './learning-engine.js?v='+hash(engine)).replace('./learning-lessons.js', './learning-lessons.js?v='+hash(lessons));
const exploreRuntime = quizImports(exploreQuiz);
const appRuntime = app.replace('./exploration-quiz.js', './exploration-quiz.runtime.js?v='+hash(exploreRuntime));
const skin = base + '\n' + holiday;
const original = template.replace('<!-- FAQ_CONTENT -->',()=>faq).replace('/* INLINE_STYLE */', () => skin + '\n' + quizStyle + '\n' + workbench).replace('./app.js', './app.runtime.js?v='+hash(appRuntime)).replace('./workspace.js', './workspace.js?v='+hash(workspace)).replace('./reader-layout.js', './reader-layout.js?v='+hash(reader));
const course = learn.replace('<!-- FAQ_CONTENT -->',()=>faq).replace('/* COURSE_STYLE */', () => skin + '\n' + learningStyle + '\n' + quizStyle + '\n' + workbench).replace('./learning.js', './learning.runtime.js?v='+hash(runtime)).replace('./reader-layout.js', './reader-layout.js?v='+hash(reader));
await Promise.all([
  writeFile(new URL('index.html', import.meta.url), course),
  writeFile(new URL('transformer.html', import.meta.url), original),
  writeFile(new URL('course.html', import.meta.url), course),
  writeFile(new URL('learning.runtime.js', import.meta.url), runtime),
  writeFile(new URL('app.runtime.js', import.meta.url), appRuntime),
  writeFile(new URL('exploration-quiz.runtime.js', import.meta.url), exploreRuntime),
]);
