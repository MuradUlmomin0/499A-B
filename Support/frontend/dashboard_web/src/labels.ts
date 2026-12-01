export function trafficName(category: string) {
  if (category === 'BenignTraffic') return 'Normal traffic'
  return category.replace(/[-_/]/g, ' ').replace(/([a-z])([A-Z][a-z])/g, '$1 $2')
}
