import { expect, test } from '@rstest/core';
import { render, screen } from '@solidjs/testing-library';
import { createSignal } from 'solid-js';

/** The smallest component the harness has to render: a signal read inside JSX. */
const Counter = () => {
  const [count, setCount] = createSignal(0);
  return (
    <button type="button" onClick={() => setCount((n) => n + 1)}>
      count: {count()}
    </button>
  );
};

test('renders a Solid component and reacts to a click', async () => {
  render(() => <Counter />);
  const button = screen.getByRole('button');
  expect(button).toHaveTextContent('count: 0');
  button.click();
  expect(await screen.findByText('count: 1')).toBeInTheDocument();
});
