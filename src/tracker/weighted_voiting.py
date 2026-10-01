def weighted_vector(confidence, coefficient, N):
  sum = 0
  for i in range(N):
    sum += confidence * coefficient

  return sum