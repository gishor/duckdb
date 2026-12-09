#include "duckdb/planner/filter/in_filter.hpp"

#include "duckdb/storage/statistics/base_statistics.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/common/operator/comparison_operators.hpp"
#include "duckdb/storage/statistics/numeric_stats.hpp"

#include <algorithm>

namespace duckdb {

namespace {

template <class T>
struct InFilterValueLessThan {
	bool operator()(const Value &lhs, const Value &rhs) const {
		return LessThan::Operation(lhs.GetValueUnsafe<T>(), rhs.GetValueUnsafe<T>());
	}
	bool operator()(const Value &lhs, const T &rhs) const {
		return LessThan::Operation(lhs.GetValueUnsafe<T>(), rhs);
	}
};

template <class T>
void SortInFilterValues(vector<Value> &values) {
	InFilterValueLessThan<T> less_than;
	if (!std::is_sorted(values.begin(), values.end(), less_than)) {
		std::sort(values.begin(), values.end(), less_than);
	}
}

template <class T>
FilterPropagateResult CheckSortedInFilterZonemap(const BaseStatistics &stats, const vector<Value> &values) {
	if (stats.GetType().InternalType() != values[0].type().InternalType()) {
		// not expected - check every value, as NumericStats::CheckZonemap does
		return NumericStats::CheckZonemap(stats, ExpressionType::COMPARE_EQUAL,
		                                  array_ptr<const Value>(values.data(), values.size()));
	}
	if (!NumericStats::HasMinMax(stats)) {
		return FilterPropagateResult::NO_PRUNING_POSSIBLE;
	}
	InFilterValueLessThan<T> less_than;
	D_ASSERT(std::is_sorted(values.begin(), values.end(), less_than));
	// the values are sorted: only the smallest value >= min can be within [min, max]
	auto min_value = NumericStats::GetMinUnsafe<T>(stats);
	auto entry = std::lower_bound(values.begin(), values.end(), min_value, less_than);
	if (entry == values.end()) {
		return FilterPropagateResult::FILTER_ALWAYS_FALSE;
	}
	return NumericStats::CheckZonemap(stats, ExpressionType::COMPARE_EQUAL, array_ptr<const Value>(&*entry, 1));
}

//! Sorts numeric IN filter values, so that CheckStatistics can use a binary search instead of a linear scan
void SortNumericInFilterValues(vector<Value> &values) {
	switch (values[0].type().InternalType()) {
	case PhysicalType::INT8:
		return SortInFilterValues<int8_t>(values);
	case PhysicalType::INT16:
		return SortInFilterValues<int16_t>(values);
	case PhysicalType::INT32:
		return SortInFilterValues<int32_t>(values);
	case PhysicalType::INT64:
		return SortInFilterValues<int64_t>(values);
	case PhysicalType::INT128:
		return SortInFilterValues<hugeint_t>(values);
	case PhysicalType::UINT8:
		return SortInFilterValues<uint8_t>(values);
	case PhysicalType::UINT16:
		return SortInFilterValues<uint16_t>(values);
	case PhysicalType::UINT32:
		return SortInFilterValues<uint32_t>(values);
	case PhysicalType::UINT64:
		return SortInFilterValues<uint64_t>(values);
	case PhysicalType::UINT128:
		return SortInFilterValues<uhugeint_t>(values);
	case PhysicalType::FLOAT:
		return SortInFilterValues<float>(values);
	case PhysicalType::DOUBLE:
		return SortInFilterValues<double>(values);
	default:
		return;
	}
}

} // namespace

InFilter::InFilter(vector<Value> values_p) : TableFilter(TableFilterType::IN_FILTER), values(std::move(values_p)) {
	for (auto &val : values) {
		if (val.IsNull()) {
			throw InternalException("InFilter constant cannot be NULL - use IsNullFilter instead");
		}
	}
	for (idx_t i = 1; i < values.size(); i++) {
		if (values[0].type() != values[i].type()) {
			throw InternalException("InFilter constants must all have the same type");
		}
	}
	if (values.empty()) {
		throw InternalException("InFilter constants cannot be empty");
	}
	SortNumericInFilterValues(values);
}

FilterPropagateResult InFilter::CheckStatistics(BaseStatistics &stats) const {
	if (!stats.CanHaveNoNull()) {
		// no non-null values are possible: always false
		return FilterPropagateResult::FILTER_ALWAYS_FALSE;
	}
	switch (values[0].type().InternalType()) {
	case PhysicalType::UINT8:
		return CheckSortedInFilterZonemap<uint8_t>(stats, values);
	case PhysicalType::UINT16:
		return CheckSortedInFilterZonemap<uint16_t>(stats, values);
	case PhysicalType::UINT32:
		return CheckSortedInFilterZonemap<uint32_t>(stats, values);
	case PhysicalType::UINT64:
		return CheckSortedInFilterZonemap<uint64_t>(stats, values);
	case PhysicalType::UINT128:
		return CheckSortedInFilterZonemap<uhugeint_t>(stats, values);
	case PhysicalType::INT8:
		return CheckSortedInFilterZonemap<int8_t>(stats, values);
	case PhysicalType::INT16:
		return CheckSortedInFilterZonemap<int16_t>(stats, values);
	case PhysicalType::INT32:
		return CheckSortedInFilterZonemap<int32_t>(stats, values);
	case PhysicalType::INT64:
		return CheckSortedInFilterZonemap<int64_t>(stats, values);
	case PhysicalType::INT128:
		return CheckSortedInFilterZonemap<hugeint_t>(stats, values);
	case PhysicalType::FLOAT:
		return CheckSortedInFilterZonemap<float>(stats, values);
	case PhysicalType::DOUBLE:
		return CheckSortedInFilterZonemap<double>(stats, values);
	case PhysicalType::VARCHAR:
		return StringStats::CheckZonemap(stats, ExpressionType::COMPARE_EQUAL,
		                                 array_ptr<const Value>(values.data(), values.size()));
	default:
		return FilterPropagateResult::NO_PRUNING_POSSIBLE;
	}
}

string InFilter::ToString(const string &column_name) const {
	string in_list;
	for (auto &val : values) {
		if (!in_list.empty()) {
			in_list += ", ";
		}
		in_list += val.ToSQLString();
	}
	return column_name + " IN (" + in_list + ")";
}

unique_ptr<Expression> InFilter::ToExpression(const Expression &column) const {
	auto result = make_uniq<BoundOperatorExpression>(ExpressionType::COMPARE_IN, LogicalType::BOOLEAN);
	result->children.push_back(column.Copy());
	for (auto &val : values) {
		result->children.push_back(make_uniq<BoundConstantExpression>(val));
	}
	return std::move(result);
}

bool InFilter::Equals(const TableFilter &other_p) const {
	if (!TableFilter::Equals(other_p)) {
		return false;
	}
	auto &other = other_p.Cast<InFilter>();
	return other.values == values;
}

unique_ptr<TableFilter> InFilter::Copy() const {
	return make_uniq<InFilter>(values);
}

} // namespace duckdb
