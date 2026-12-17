/** A ring that spins while a request is in flight, sized to the text beside it. */
const Spinner = () => (
  <span
    class="inline-block size-3 animate-spin rounded-full border-2 border-neutral-400 border-t-transparent dark:border-neutral-500"
    aria-hidden="true"
  />
);

export default Spinner;
