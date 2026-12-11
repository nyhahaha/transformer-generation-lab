let count=0;
const words=['Good!','Perfect!','Amazing!','Unbelievable!'];
export function celebrate(box){
  const word=words[count++%words.length];
  box.innerHTML=`<strong class="quiz-cheer">${word}</strong><span class="quiz-sparkles" aria-hidden="true">${Array.from({length:7},(_,i)=>`<i style="--spark:${i}">✦</i>`).join('')}</span>`;
  box.hidden=false;
}
